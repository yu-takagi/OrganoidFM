#!/bin/bash
set -euo pipefail

DATA_ROOT="${1:-/data/organoid-bench}"
echo "Download root: $DATA_ROOT"
mkdir -p "$DATA_ROOT"

download_zenodo() {
    local record_id=$1
    local target_dir=$2
    mkdir -p "$target_dir"
    echo "  Downloading Zenodo record $record_id → $target_dir"
    if command -v zenodo_get &> /dev/null; then
        cd "$target_dir" && zenodo_get "$record_id"
    else
        echo "  [WARN] zenodo_get not found. Install: pip install zenodo_get"
        echo "  Manual download: https://zenodo.org/records/$record_id"
    fi
}

echo "[1/12] Tellu"
download_zenodo 6768583 "$DATA_ROOT/tellu"

echo "[2/12] OrgaQuant"
mkdir -p "$DATA_ROOT/orgaquant"
echo "  Manual download required: https://osf.io/etz8r/"
echo "  Download and extract to $DATA_ROOT/orgaquant/"

echo "[3/12] MultiOrg"
mkdir -p "$DATA_ROOT/multiorg"
if command -v kaggle &> /dev/null; then
    kaggle datasets download -d christinabukas/mutliorg -p "$DATA_ROOT/multiorg" --unzip
else
    echo "  [WARN] kaggle CLI not found. Install: pip install kaggle"
    echo "  Manual: https://www.kaggle.com/datasets/christinabukas/mutliorg"
fi

echo "[4/12] OrganoIDNetData"
download_zenodo 10643410 "$DATA_ROOT/organoidnetdata"

echo "[5/12] OrgaSegment"
download_zenodo 10278229 "$DATA_ROOT/orgasegment"

echo "[6/12] 1400 Brain"
download_zenodo 10301912 "$DATA_ROOT/brain1400"

echo "[7/12] OrganoLabeler"
mkdir -p "$DATA_ROOT/organolabeler"
if command -v kaggle &> /dev/null; then
    kaggle datasets download -d burakkahveci/brain-organoid-and-embryoid-bodies-organolabeling \
        -p "$DATA_ROOT/organolabeler" --unzip
else
    echo "  Manual: https://www.kaggle.com/datasets/burakkahveci/brain-organoid-and-embryoid-bodies-organolabeling"
fi

echo "[8/12] CF Respiratory"
mkdir -p "$DATA_ROOT/cf_respiratory"
echo "  Manual download: https://osf.io/4savy/"
echo "  Extract to $DATA_ROOT/cf_respiratory/"

echo "[9/12] OPARA"
mkdir -p "$DATA_ROOT/opara"
echo "  Manual download: https://opara.zih.tu-dresden.de/items/18a5f049-cd70-4f94-8a7e-0725884ce0b6/full"
echo "  Extract to $DATA_ROOT/opara/"

echo "[10/12] Organoid-Classifier"
mkdir -p "$DATA_ROOT/organoid_classifier"
echo "  Manual download: https://figshare.com/articles/journal_contribution/24616506"
echo "  Extract to $DATA_ROOT/organoid_classifier/"

echo "[11/12] Afting Retinal"
download_zenodo 17202714 "$DATA_ROOT/afting"

echo "[12/12] OrganoID"
mkdir -p "$DATA_ROOT/organoid_ds"
echo "  Manual download: https://osf.io/xmes4/"
echo "  Extract to $DATA_ROOT/organoid_ds/"

echo ""
echo "========================================="
echo "Download complete (some require manual DL)"
echo "Next: Run inspect_dataset.py for each dataset"
echo "  python scripts/explore/inspect_dataset.py --data_dir $DATA_ROOT/<name>"
echo "========================================="
