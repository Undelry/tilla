#!/bin/bash
# download_bci_iv_2a.sh — BCI Competition IV 2a データセットのダウンロード
DEST_DIR="data/bci_iv_2a/raw"
BASE_URL="http://bnci-horizon-2020.eu/database/data-sets/001-2014"
mkdir -p "$DEST_DIR"
for SUBJ in $(seq -w 1 9); do
    for SESSION in T E; do
        FILE="A0${SUBJ}${SESSION}.mat"
        URL="${BASE_URL}/${FILE}"
        if [ -f "${DEST_DIR}/${FILE}" ]; then
            echo "Already exists: ${FILE}"
        else
            echo "Downloading ${FILE}..."
            curl -L -o "${DEST_DIR}/${FILE}" "${URL}"
        fi
    done
done
echo "Done. Files:"
ls -la "${DEST_DIR}/"
