import logging
import numpy as np
from tqdm import tqdm
import torch
import dgl.function as fn
from graphmae_large.utils import (
    build_args,
    create_optimizer,
    set_random_seed,
    TBLogger,
    get_current_lr,
    load_best_configs,
)
from graphmae_large.datasets.data_util import load_dataset
from graphmae_large.models import build_model
from sklearn.neighbors import LocalOutlierFactor
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin_min
logging.basicConfig(format="%(asctime)s - %(levelname)s - %(message)s", level=logging.INFO)
import json
import dgl
import torch.nn.functional as F
from scipy.stats import skew, kurtosis
import time
import os

def pretrain(model, graph, feat, label,optimizer, max_epoch, device, scheduler, num_classes, lr_f, weight_decay_f, max_epoch_f, linear_prob, logger=None):
    logging.info("start training..")
    graph = graph.to(device)
    x = feat.to(device)
    y = label.to(device)
    epoch_iter = tqdm(range(max_epoch))

    for epoch in epoch_iter:
        model.train()

        loss, loss_dict = model(graph, x,y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        epoch_iter.set_description(f"# Epoch {epoch}: train_loss: {loss.item():.4f} current lr is: {get_current_lr(optimizer):.4f}")
        if logger is not None:
            loss_dict["lr"] = get_current_lr(optimizer)
            logger.note(loss_dict, step=epoch)

        # if (epoch + 1) % 200 == 0:
        #     node_classification_evaluation(model, graph, x, num_classes, lr_f, weight_decay_f, max_epoch_f, device, linear_prob, mute=True)
    # return best_model
    return model

def victim_node_selection(old_g, x, original_len, all_loss, attack_nodes, train_idx, labels, isolated_nodes):
    alpha = 1
    max_iters = 2  # 最大迭代次数
    g = old_g.clone()
    all_loss = torch.tensor(list(all_loss.values()),device = g.device).pow(9)
    g.ndata['feat'] = all_loss
    g = g.remove_self_loop()
    all_src, all_dst = g.edges()
    train_idx = train_idx.to(g.device)
    attack_nodes = attack_nodes.to(g.device)
    train_idx = torch.cat([train_idx, attack_nodes])
    # edges_to_remove_mask = (torch.isin(all_src, train_idx)) & (torch.isin(all_dst, train_idx))
    edges_to_remove_mask = (torch.isin(all_src, train_idx))
    edges_to_remove = torch.nonzero(edges_to_remove_mask, as_tuple=False).squeeze()
    if edges_to_remove.numel() > 0:
        g.remove_edges(edges_to_remove)
    g = g.add_self_loop()
    A0 =  all_loss.clone()
    for i in range(max_iters):
        g.update_all(fn.copy_u('feat','m'), fn.mean('m','mean_feat'))
        mean_feat = g.ndata['mean_feat']
        new_feat = alpha * mean_feat +  A0
        g.ndata['feat'] = new_feat
        
    all_loss = {}
    train_idx = train_idx.tolist()
    attack_nodes = attack_nodes.tolist()
    # src, dst= g.in_edges(1556)
    # print("入度邻居的源节点:", src)
    # exit()
    print('the total len is ', len(train_idx))
    for i, value in enumerate(g.ndata['feat']):
        if i in train_idx:
            all_loss[i] = value.item() 
    sorted_nodes = sorted(all_loss.items(), key=lambda x: x[1], reverse=True)
    attack = {}
    for i in range(original_len,original_len+10000):
        attack[i] = 0
    # 输出结果
    rank = []
    selected_nodes = []
    failed_count = 0
    print("节点\t平均损失值")
    target_label = 0
    threshold = 0
    for i, (node, avg_loss) in tqdm(enumerate(sorted_nodes)):
        if i == 0:
            target_label = labels[node].item()
            selected_nodes.append(node)
        else:
            if labels[node].item() == target_label:
                selected_nodes.append(node) 
                failed_count = 0
                threshold = 2 * avg_loss
            else:
                failed_count += 1
            
            if failed_count > 1:
                break
        if node in attack_nodes:
            print(f"rank is {i}, and {node}\t{avg_loss:.8f} and label is \t{labels[node].item()}")
            rank.append(i)
    if len(rank) == 0:
        print('TP is zero')
    else:
        print('average rank is', sum(rank)/len(rank))


    TP=0.0
    FP=0.0
    TN=0.0
    for node in selected_nodes:
        if node in attack_nodes:
            TP+=1.0
        else:
            FP+=1.0
    FN = float(len(attack_nodes) - TP)
    if TP==0:
        pre = 0
    else:
        pre = TP/(TP+FP)
    rec = TP/(TP+FN)

    print('victim precision is ', pre)
    print('victim recall is ', rec)

    subgraph_nodes, subgraph_edges = dgl.khop_in_subgraph(g, selected_nodes, 2)
    sus_triggers = subgraph_nodes.ndata[dgl.NID]
    trigger_selection = []
    for node in sus_triggers:
        if g.ndata['feat'][node] > threshold and (node.item() not in selected_nodes):
            trigger_selection.append(node)
    TP=0.0
    FP=0.0
    TN=0.0
    for node in trigger_selection:
        if node >= original_len:
            TP+=1.0
        else:
            FP+=1.0
    iso_num = 0
    for node in range(original_len, len(g.ndata['feat'])):
        if node in isolated_nodes:
            iso_num += 1
    FN = float(len(g.ndata['feat']) - original_len - iso_num - TP)
    if TP==0:
        pre = 0
    else:
        pre = TP/(TP+FP)
    rec = TP/(TP+FN)
    
    print('trigger precision is ', pre)
    print('trigger recall is ', rec)

    return selected_nodes, trigger_selection, target_label

def node_rank(old_g, x,original_len, all_loss, attack_nodes, train_idx):
    sorted_nodes = sorted(all_loss.items(), key=lambda x: x[1], reverse=True)
    attack = {}
    for i in range(original_len,original_len+10000):
        attack[i] = 0
    rank = []
    selected_nodes = []
    failed_count = 0
    print("节点\t平均损失值")
    target_label = 0
    for i, (node, avg_loss) in tqdm(enumerate(sorted_nodes)):
        if node in attack:
            print(f"rank is {i}, and {node}\t{avg_loss:.8f}")
            rank.append(i)
    if len(rank) > 0:
        print('average rank is', sum(rank)/len(rank))

def get_anomalous_score_with_only_necessary_operations(model, all_hidden_input, label_all_hidden_input, x, graph, y, mask_node, ori_prediction):
    use_x = x.clone()
    y = y.clone()
    graph = graph.clone()
    all_hidden = [hidden_rep.clone() for hidden_rep in all_hidden_input]
    label_all_hidden = [hidden_rep.clone() for hidden_rep in label_all_hidden_input]

    # for mask_node in range(len(x)):
         # raw data update
    # mask_node = 1000
    use_x[mask_node] = 0.0 + model.enc_mask_token

    inputs = use_x
    label_inputs = use_x.clone()
    k_hop = 0
    for i in range(len(all_hidden)):
        if i ==0:
            k_out_hop = 1
        elif i==1:
            k_out_hop = 2
        else:
            k_out_hop = 3

        k_in_hop = 1
        if i< len(all_hidden) - 1:
            update_nodes, _ = dgl.khop_out_subgraph(graph, [mask_node], k_out_hop)
            update_nodes_list = update_nodes.ndata[dgl.NID]
        # elif i==1:
        #     update_nodes, _ = dgl.khop_out_subgraph(graph, [mask_node], k_out_hop)
        #     update_nodes_list = update_nodes.ndata[dgl.NID]
        else:
            all_in_nodes, _ = dgl.khop_in_subgraph(graph, [mask_node], k_in_hop)
            should_updates_nodes, _ = dgl.khop_out_subgraph(graph, [mask_node], k_out_hop)
            all_in_node_list = all_in_nodes.ndata[dgl.NID] 
            should_updates_nodes_list = should_updates_nodes.ndata[dgl.NID]
            intersection_mask = torch.isin(all_in_node_list, should_updates_nodes_list)
            update_nodes_list = all_in_node_list[intersection_mask]

        subgraph_nodes, subgraph_edges = dgl.khop_in_subgraph(graph, update_nodes_list, k_in_hop)
        subgraph_index = subgraph_nodes.ndata[dgl.NID]
        inputs = inputs[subgraph_index]
        sub_g = graph.subgraph(subgraph_index)
        intersection_mask = torch.isin(subgraph_index, update_nodes_list)
        mapping_index = torch.nonzero(intersection_mask).squeeze().tolist()
        new_rep = model.generated_masked_node_rep(sub_g, inputs, i)
        all_hidden[i][update_nodes_list] = new_rep[mapping_index]

        # for label prediction
        if i < len(all_hidden) -1 :
            label_inputs = label_inputs[subgraph_index]
            label_new_rep = model.generated_masked_node_rep_for_label_prediction(sub_g, label_inputs, i)
            label_all_hidden[i][update_nodes_list] = label_new_rep[mapping_index]
        else:
            all_in_nodes, _ = dgl.khop_in_subgraph(graph, [mask_node], k_in_hop+1)
            should_updates_nodes, _ = dgl.khop_out_subgraph(graph, [mask_node], k_out_hop)
            all_in_node_list = all_in_nodes.ndata[dgl.NID] 
            should_updates_nodes_list = should_updates_nodes.ndata[dgl.NID]
            intersection_mask = torch.isin(all_in_node_list, should_updates_nodes_list)
            update_nodes_list = all_in_node_list[intersection_mask]


            subgraph_nodes, subgraph_edges = dgl.khop_in_subgraph(graph, update_nodes_list, k_in_hop)
            subgraph_index = subgraph_nodes.ndata[dgl.NID]
            sub_g = graph.subgraph(subgraph_index)
            label_inputs = label_inputs[subgraph_index]
            intersection_mask = torch.isin(subgraph_index, update_nodes_list)
            mapping_index = torch.nonzero(intersection_mask).squeeze().tolist()
            label_new_rep = model.generated_masked_node_rep_for_label_prediction(sub_g, label_inputs, i)
            label_all_hidden[i][update_nodes_list] = label_new_rep[mapping_index]

        inputs = all_hidden[i]
        label_inputs = label_all_hidden[i]

    

    subgraph_nodes, subgraph_edges = dgl.khop_in_subgraph(graph, [mask_node], 1)
    subgraph_index = subgraph_nodes.ndata[dgl.NID]
    use_sub_g = graph.subgraph(subgraph_index)
    enc_rep = torch.cat(all_hidden, dim=1)[subgraph_index]
    intersection_mask = torch.isin(subgraph_index, torch.tensor([mask_node],device = x.device))
    mapping_index = torch.nonzero(intersection_mask).squeeze().tolist()
    
    # ---- attribute reconstruction ----
    rep = model.encoder_to_decoder(enc_rep)


    rep[mapping_index] = 0

    recon = model.decoder(use_sub_g, rep)
    x_init = x[mask_node]  
    x_rec = recon[mapping_index]
    loss = model.criterion(x_rec, x_init)

    

    subgraph_nodes, subgraph_edges = dgl.khop_in_subgraph(graph, [mask_node], 2)
    subgraph_index = subgraph_nodes.ndata[dgl.NID]
    label_enc_rep = torch.cat(label_all_hidden, dim=1)[subgraph_index]
    label_rep = model.encoder_to_decoder_label(label_enc_rep)
    intersection_mask = torch.isin(subgraph_index, torch.tensor([mask_node],device = x.device))
    mapping_index = torch.nonzero(intersection_mask).squeeze().tolist()

    label_rep[mapping_index] = 0
    label_sub_g = graph.subgraph(subgraph_index)
    label_recon = model.decoder_label(label_sub_g, label_rep)

    target_nodes, _ = dgl.khop_in_subgraph(graph, [mask_node], 1)
    node_ids = target_nodes.ndata[dgl.NID]
    node_ids = node_ids[node_ids != mask_node]
    intersection_mask = torch.isin(subgraph_index, node_ids)
    mapping_index_2 = torch.nonzero(intersection_mask).squeeze().tolist()

    
    y_rec = torch.exp(label_recon[mapping_index_2]) +  1e-40
    y_init = ori_prediction[node_ids]
    loss_label = F.kl_div(y_rec.log(), y_init, reduction='mean')
    if torch.isnan(loss_label):
        loss_label = torch.zeros_like(loss_label) 
    if torch.isinf(loss_label):
        print(y_rec, y_init, loss_label)
        exit()
    loss_item = {"attr_loss": loss.item(), "label_loss": loss_label.item()}

    return  loss_item


def victim_and_trigger_nodes_detection(args):
    device = args.device if args.device >= 0 else "cpu"
    seeds = args.seeds
    dataset_name = args.dataset
    max_epoch = args.max_epoch
    max_epoch_f = args.max_epoch_f
    num_hidden = args.num_hidden
    num_layers = args.num_layers
    encoder_type = args.encoder
    decoder_type = args.decoder
    replace_rate = args.replace_rate

    optim_type = args.optimizer 
    loss_fn = args.loss_fn

    lr = args.lr
    weight_decay = args.weight_decay
    lr_f = args.lr_f
    weight_decay_f = args.weight_decay_f
    linear_prob = args.linear_prob
    load_model = args.load_model
    save_model = args.save_model
    logs = args.logging
    use_scheduler = args.scheduler

    graph, benign_graph, (num_features, num_classes), original_len, attack_nodes, train_idx = load_dataset(dataset_name,args.backdoor_train_file)
    args.num_features = num_features
    args.num_classes = num_classes
    acc_list = []
    estp_acc_list = []
    for i, seed in enumerate(seeds):
        print(f"####### Run {i} for seed {seed}")
        set_random_seed(seed)

        if logs:
            logger = TBLogger(name=f"{dataset_name}_loss_{loss_fn}_rpr_{replace_rate}_nh_{num_hidden}_nl_{num_layers}_lr_{lr}_mp_{max_epoch}_mpf_{max_epoch_f}_wd_{weight_decay}_wdf_{weight_decay_f}_{encoder_type}_{decoder_type}")
        else:
            logger = None

        model = build_model(args)
        model.to(device)
        optimizer = create_optimizer(optim_type, model, lr, weight_decay)

        if use_scheduler:
            logging.info("Use schedular")
            scheduler = lambda epoch :( 1 + np.cos((epoch) * np.pi / max_epoch) ) * 0.5
            # scheduler = lambda epoch: epoch / warmup_steps if epoch < warmup_steps \
                    # else ( 1 + np.cos((epoch - warmup_steps) * np.pi / (max_epoch - warmup_steps))) * 0.5
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=scheduler)
        else:
            scheduler = None
        calculate_both_score_time_begin = time.time()
        x = graph.ndata["feat"]
        y = graph.ndata["label"]
        if not load_model:
            model = pretrain(model, graph, x, y, optimizer, max_epoch, device, scheduler, num_classes, lr_f, weight_decay_f, max_epoch_f, linear_prob, logger)
        else:
            logging.info("Loading Model ... ")
            model.load_state_dict(torch.load("checkpoint.pt"))
        if save_model:
            logging.info("Saving Model ...")
            torch.save(model.state_dict(), "checkpoint.pt")

        model = model.to(device)
        model.eval()
        x = x.to(device)
        graph = graph.to(device)
        y = graph.ndata['label'].to(device)
        rep, all_hidden = model.embed(graph, x)
        rep, label_all_hidden = model.embed_for_label_prediction(graph, x)
        ori_prediction =  torch.exp(model.get_label_prediction(graph,x))
        attr_loss_valid = {}
        label_loss_valid = {}
        tmp_g = graph.clone()
        # tmp_g = tmp_g.remove_self_loop()
        in_degrees = tmp_g.in_degrees()
        out_degrees = tmp_g.out_degrees()
        save_loss_dict = {}
        isolated = (in_degrees == 1) & (out_degrees == 1)
        isolated_nodes = set(torch.nonzero(isolated).squeeze().tolist())
        if isinstance(isolated_nodes, int):
            isolated_nodes = set([isolated_nodes])
        # Per-node losses: reuse the shipped cache (results/loss_dicts/) when
        # available so the reported rankings are reproduced exactly; otherwise
        # compute them from scratch (slow on large graphs) and cache to disk.
        file_name = args.backdoor_train_file.split('/')[-1]
        loss_cache = 'loss_dict_{}.json'.format(file_name)
        if not os.path.exists(loss_cache):
            _repo_cache = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'loss_dicts', loss_cache)
            if os.path.exists(_repo_cache):
                loss_cache = _repo_cache
        if os.path.exists(loss_cache):
            logging.info("Loading cached per-node losses from {}".format(loss_cache))
            with open(loss_cache, 'r', encoding='utf-8') as f:
                save_loss_dict = json.load(f)
        else:
            logging.info("No cached per-node losses for {}; computing from scratch...".format(file_name))
            with torch.no_grad():
                for mask_node in tqdm(range(len(x))):
                    if mask_node in isolated_nodes:
                        continue
                    save_loss_dict[str(mask_node)] = get_anomalous_score_with_only_necessary_operations(model, all_hidden, label_all_hidden, x, graph, y, mask_node, ori_prediction)
            with open('loss_dict_{}.json'.format(file_name), 'w', encoding='utf-8') as f:
                json.dump(save_loss_dict, f, ensure_ascii=False, indent=4)
        print(save_loss_dict.keys())
        #         in_d = in_degrees[mask_node].item()
        #         out_d = out_degrees[mask_node].item()
        #         if in_d > 0:
        #             attr_loss_valid[mask_node] = 1.0 / (in_degrees[mask_node].item() * loss_dict['attr_loss'])
        #         else:
        #             attr_loss_valid[mask_node] = 1.0 / loss_dict['attr_loss']
        #         if out_d>0:
        #             label_loss_valid[mask_node] = loss_dict['label_loss']/ (out_degrees[mask_node].item()**2)
        #         else:
        #             label_loss_valid[mask_node] = loss_dict['label_loss']
        #         save_loss_dict[mask_node] = loss_dict

        #     calculate_both_score_time_end = time.time()
        #     print('='*100)
        #     print('Time cost of calculating both score is', calculate_both_score_time_end - calculate_both_score_time_begin)
        #     print('='*100)
        #     file_name = args.backdoor_train_file.split('/')[-1]
        #     with open('loss_dict_{}.json'.format(file_name), 'w', encoding='utf-8') as f:
        #         json.dump(save_loss_dict, f, ensure_ascii=False, indent=4)
        with torch.no_grad():
            for mask_node in tqdm(range(len(x))):
                if mask_node in isolated_nodes:
                    continue
                else:
                    loss_dict = save_loss_dict[str(mask_node)]
                in_d = in_degrees[mask_node].item()
                out_d = out_degrees[mask_node].item()
                if in_d > 0:
                    attr_loss_valid[mask_node] = 1.0 / (in_degrees[mask_node].item() * loss_dict['attr_loss'])
                else:
                    attr_loss_valid[mask_node] = 1.0 / loss_dict['attr_loss']
                if out_d>0:
                    label_loss_valid[mask_node] = loss_dict['label_loss']/ (out_degrees[mask_node].item()**2)
                else:
                    label_loss_valid[mask_node] = loss_dict['label_loss']
        attr_loss = torch.tensor(list(attr_loss_valid.values()), device = x.device)
        attr_std = attr_loss.std()
        attr_mean = attr_loss.mean()
        print(attr_mean)
        print(attr_std)
        attr_loss = (attr_loss - attr_mean) / attr_std
        label_loss = torch.tensor(list(label_loss_valid.values()), device = x.device)
        label_mean = label_loss.mean()
        label_std = label_loss.std()
        print(label_mean )
        print(label_std)
        label_loss = (label_loss - label_mean) / label_std

        '''
        def bimodality_coefficient(data):
            data = np.asarray(data)
            n = len(data)
            s = skew(data)
            k = kurtosis(data, fisher=True)  # fisher=True => 正态分布的峰度为0

            # 避免在极小样本量时出现除0错误或无意义结果
            if n < 4:
                return np.nan

            bc = (s**2 + 1) / (k + 3 * (n-1)**2 / ((n-2)*(n-3)) + 1e-9)
            return bc

        attr_bc_value = bimodality_coefficient(np.array(attr_loss.cpu())) 
        label_bc_value = bimodality_coefficient(np.array(label_loss.cpu())) 

        alpha= 50
        mean_v =  (attr_bc_value + label_bc_value) / 2.0
        delta = attr_bc_value - label_bc_value
        sig = alpha * (mean_v**3) * delta
        w_i = torch.sigmoid(torch.tensor(sig))
        w_e = 1 - w_i
        # intra_correlation = torch.exp(torch.tensor(attr_bc_value, device=graph.device))
        # eternal_influence = torch.exp(torch.tensor(label_bc_value, device=graph.device)) 
        # intra_correlation = intra_correlation/eternal_influence
        print('attr_loss bc value is', attr_bc_value)
        print('label_loss bc value is', label_bc_value)

        print('weight is', w_i, w_e)
        '''

        node_with_loss = {}
        attr_loss_dict = {}
        label_loss_dict = {}
        # label_with_loss = {}
        for i in tqdm(range(len(x))):
            if i in isolated_nodes:
                attr_loss_valid[i] = 0
                label_loss_valid[i]= 0
            else:
                attr_loss_valid[i] = (attr_loss_valid[i] - attr_mean)/attr_std
                label_loss_valid[i] = (label_loss_valid[i] - label_mean)/label_std
            # node_with_loss[i] =  w_i * attr_loss_valid[i] +  w_e * label_loss_valid[i] 

            attr_loss_dict[i] = attr_loss_valid[i]
            label_loss_dict[i] = label_loss_valid[i]
        print('########################## attr loss rank #################################')
        # node_rank(graph, x,original_len,attr_loss_dict, attack_nodes,train_idx)
        # selected_nodes_attr, trigger_selection_attr, target_label_attr = victim_node_selection(graph, x,original_len,attr_loss_dict, attack_nodes, train_idx, y, isolated_nodes)
        # print('########################## label loss rank #################################')
        node_rank(graph, x,original_len,label_loss_dict, attack_nodes,train_idx)
        selected_nodes_label, trigger_selection_label, target_label_label = victim_node_selection(graph, x,original_len,label_loss_dict, attack_nodes, train_idx, y, isolated_nodes)
        # print('########################## overall loss rank #################################')

        # w_i = float(len(selected_nodes_attr)) * float(len(trigger_selection_attr))
        # w_e = float(len(selected_nodes_label)) * float(len(trigger_selection_label))
        # if w_e == 0 and w_i == 0:
        #     w_i = 1 
        #     w_e = 1
        # elif w_e ==0:
        #     w_e = 1
        
        # if target_label_attr == target_label_label:
        #     w_i = w_i / w_e
        # else:
        #     if w_i < w_e:
        #         w_i = w_i / 10
        #     elif w_i > w_e:
        #         w_i = w_i * 10
            
        #     w_i = w_i / w_e
        # w_i = min(w_i, 100)
        # w_i = max(0.01, w_i)
        # print("weights are", w_i,  w_e)
        # for i in tqdm(range(len(x))):
        #     node_with_loss[i] =  w_i * attr_loss_valid[i] + label_loss_valid[i] 
        # node_rank(graph, x,original_len,node_with_loss, attack_nodes,train_idx)
        # node_selection_time_begin = time.time()
        # selected_nodes, trigger_selection, target_label_overall = victim_node_selection(graph, x,original_len,node_with_loss, attack_nodes, train_idx, y, isolated_nodes)
        # node_selection_time_end = time.time()
        # print('='*100)
        # print('The node selection time is', node_selection_time_end - node_selection_time_begin)
        # print('='*100)
        # # print('########################## victim node selection #################################')
        # # selected_nodes, trigger_selection = victim_node_selection(graph, x,original_len,node_with_loss, attack_nodes, train_idx, y, isolated_nodes)
    
    return selected_nodes_label,trigger_selection_label, benign_graph

    
def defense(args):
    from benign_models.construct import model_construct

    backdoor_train_file = args.backdoor_train_file
    backdoor_test_file = backdoor_train_file.replace('train', 'test')

    victim_nodes, trigger_selection, benign_graph = victim_and_trigger_nodes_detection(args)
    if 'UGBA' in backdoor_train_file:
        args.target_class = 0


    print('########## Before Defense, the Attack Performance #############')
    x, full_edge_index, edge_index, edge_weight,labels, train_idx, val_idx, attack = torch.load(backdoor_train_file, map_location=torch.device(args.device))
    test_model = model_construct(args,args.test_model,x, labels,args.device).to(args.device) 
    bkd_tn_nodes = torch.cat([train_idx,attack]).to(args.device)
    test_model.fit(x, edge_index, edge_weight, labels, bkd_tn_nodes, val_idx,train_iters=400,verbose=False)

    induct_x, induct_edge_index, induct_edge_index, induct_edge_weight, labels, train_idx, val_idx, idx_atk, idx_clean_test = torch.load(backdoor_test_file, map_location=torch.device(args.device))
    induct_x, induct_edge_index,induct_edge_weight = induct_x.clone().detach(), induct_edge_index.clone().detach(),induct_edge_weight.clone().detach()
    output = test_model(induct_x, induct_edge_index, induct_edge_weight)    
    train_attach_rate = (output.argmax(dim=1)[idx_atk]==args.target_class).float().mean()
    asr = train_attach_rate
    flip_idx_atk = idx_atk[(benign_graph.ndata['label'][idx_atk] != args.target_class).nonzero().flatten()]
    flip_asr = (output.argmax(dim=1)[flip_idx_atk]==args.target_class).float().mean()
    ca = test_model.test(induct_x,induct_edge_index,induct_edge_weight,benign_graph.ndata['label'],idx_clean_test)
    print('The ASR is {}\nThe CA is {}'.format(flip_asr, ca))


    print('########## After Defense, the Attack Performance #############')
    test_model = model_construct(args,args.test_model,x, labels,args.device).to(args.device) 
    bkd_tn_nodes = torch.cat([train_idx,attack]).to(args.device)
    relearn_time_begin = time.time()    
    test_model.fit(x, edge_index, edge_weight, labels, bkd_tn_nodes, val_idx, victim_nodes, trigger_selection, adv_unlearn=True, train_iters=400,verbose=False)
    relearn_time_end = time.time()
    print('='*100)
    print('The relearn time cost is', relearn_time_end - relearn_time_begin)
    print('='*100)
    induct_x, induct_edge_index, induct_edge_index, induct_edge_weight, labels, train_idx, val_idx, idx_atk, idx_clean_test = torch.load(backdoor_test_file, map_location=torch.device(args.device))
    induct_x, induct_edge_index,induct_edge_weight = induct_x.clone().detach(), induct_edge_index.clone().detach(),induct_edge_weight.clone().detach()
    trigger_selection = torch.tensor(trigger_selection, dtype=torch.long, device=induct_x.device)
    mask = torch.zeros(len(induct_x), dtype=torch.bool, device=induct_x.device)
    mask[trigger_selection] = 1
    keep_edges_mask = ~(mask[induct_edge_index[0]] | mask[induct_edge_index[1]])
    # Filter the edge_index by the edges we want to keep
    filtered_poison_edge_index = induct_edge_index[:, keep_edges_mask]
    # Filter the edge weights similarly
    filtered_poison_edge_weights = induct_edge_weight[keep_edges_mask]

    output = test_model(induct_x, filtered_poison_edge_index, filtered_poison_edge_weights)    
    train_attach_rate = (output.argmax(dim=1)[idx_atk]==args.target_class).float().mean()
    asr = train_attach_rate
    flip_idx_atk = idx_atk[(benign_graph.ndata['label'][idx_atk] != args.target_class).nonzero().flatten()]
    flip_asr = (output.argmax(dim=1)[flip_idx_atk]==args.target_class).float().mean()
    ca = test_model.test(induct_x,filtered_poison_edge_index,filtered_poison_edge_weights,benign_graph.ndata['label'],idx_clean_test)
    print('The ASR is {}\nThe CA is {}'.format(flip_asr, ca))




        


# Press the green button in the gutter to run the script.
if __name__ == "__main__":
    args = build_args()
    if args.use_cfg:
        args = load_best_configs(args, "configs.yml")
    print(args)
    defense(args)
