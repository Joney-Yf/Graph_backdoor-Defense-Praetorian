#!/bin/bash
# Download the pre-generated poisoned benchmark datasets from the GitHub
# release and unpack them at the repository root.
#
# Usage:
#   bash scripts/download_datasets.sh               # all datasets (~4.5 GB)
#   bash scripts/download_datasets.sh cora pubmed   # only the named ones
#   # choices: cora | pubmed | flickr | arxiv | adaptive | cleanlabel | weakstrong
set -e

RELEASE_URL="https://github.com/Joney-Yf/Graph_backdoor-Defense-Praetorian/releases/download/v1.0.0"

cd "$(dirname "$0")/.."

download() {
  local name=$1 archive=$2 dir=$3
  echo "Downloading ${name} datasets -> ./${dir}/ ..."
  curl -L -o "$archive" "${RELEASE_URL}/${archive}"
  tar -xzf "$archive"
  rm -f "$archive"
}

WANT="${*:-cora pubmed flickr arxiv adaptive cleanlabel weakstrong}"

for name in $WANT; do
  case $name in
    cora)      download cora      praetorian_cora_datasets.tar.gz        Cora ;;
    pubmed)    download pubmed    praetorian_pubmed_datasets.tar.gz      Pubmed ;;
    flickr)    download flickr    praetorian_flickr_datasets.tar.gz      Flickr ;;
    arxiv)     download arxiv     praetorian_arxiv_datasets.tar.gz       arxiv ;;
    adaptive)  download adaptive  praetorian_adaptive_datasets.tar.gz    adaptive_attack ;;
    cleanlabel) download cleanlabel praetorian_cleanlabel_datasets.tar.gz clean_label ;;
    weakstrong) download weakstrong praetorian_weakstrong_datasets.tar.gz weak_learn_strong_test ;;
    *) echo "unknown dataset: $name (choices: cora pubmed flickr arxiv adaptive cleanlabel weakstrong)"; exit 1 ;;
  esac
done

echo "Done:"
for d in Cora Pubmed Flickr arxiv adaptive_attack clean_label weak_learn_strong_test; do
  [ -d "$d" ] && echo "  $d/: $(ls "$d" | wc -l) files"
done
