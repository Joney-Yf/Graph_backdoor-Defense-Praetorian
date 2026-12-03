#!/bin/bash
# Download the pre-generated poisoned benchmark datasets from the GitHub
# release and unpack them into ./Cora/ and ./Pubmed/ at the repository root.
set -e

RELEASE_URL="https://github.com/Joney-Yf/Graph_backdoor-Defense-Praetorian/releases/download/v1.0.0"

cd "$(dirname "$0")/.."

echo "Downloading Cora poisoned datasets (~76 MB)..."
curl -L -o praetorian_cora_datasets.tar.gz "${RELEASE_URL}/praetorian_cora_datasets.tar.gz"

echo "Downloading PubMed poisoned datasets (~340 MB)..."
curl -L -o praetorian_pubmed_datasets.tar.gz "${RELEASE_URL}/praetorian_pubmed_datasets.tar.gz"

echo "Extracting..."
tar -xzf praetorian_cora_datasets.tar.gz    # -> ./Cora
tar -xzf praetorian_pubmed_datasets.tar.gz  # -> ./Pubmed
rm -f praetorian_cora_datasets.tar.gz praetorian_pubmed_datasets.tar.gz

echo "Done:"
ls Cora | head -3
echo "($(ls Cora | wc -l) files in Cora/, $(ls Pubmed | wc -l) files in Pubmed/)"
