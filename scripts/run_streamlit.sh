#!/usr/bin/env bash

# Launch the Streamlit application from the project root.
#
# Usage:
#   bash scripts/run_streamlit.sh

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cd "$PROJECT_ROOT"

if [ ! -f "config.yaml" ]; then
    echo "Configuration file not found: config.yaml"
    echo "Create or restore config.yaml in the project root."
    exit 1
fi

if [ ! -f "data/vocab/chord_vocabulary.json" ]; then
    echo "Chord vocabulary not found: data/vocab/chord_vocabulary.json"
    echo "Run: python scripts/prepare_data.py"
    exit 1
fi

echo "Starting the Chord Progression RLHF Streamlit app..."
streamlit run app/streamlit_app.py