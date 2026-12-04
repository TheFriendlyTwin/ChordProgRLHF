# Chord Progression Generation with RLHF

This project generates chord progressions from the Chordonomicon dataset,
renders them as MIDI audio, collects 0-5 star user ratings in Streamlit,
and improves the generation policy using RLHF with PPO.

## Data preparation

Place your cleaned Chordonomicon CSV file in a known location, then run:

```bash
python prepare_data.py   --input path/to/chordonomicon_clean.csv   --output-dir data/processed   --vocab-dir data/vocab   --min-frequency 10   --min-progression-length 2
```

The script will create:

```text
data/processed/train.csv
data/processed/validation.csv
data/processed/test.csv
data/processed/preparation_report.json
data/vocab/chord_vocabulary.json
data/vocab/transition_matrix.npz
```

## Important processing rules

- Section labels are removed, but chord alterations such as `(b9)`, `(#11)`,
  and `(add9)` are preserved.
- Slash-bass information is removed, so `C/E` becomes `C`.
- Enharmonic flat roots are standardised to sharp roots:
  - `Bb` becomes `A#`
  - `Db` becomes `C#`
  - `Eb` becomes `D#`
  - `Gb` becomes `F#`
  - `Ab` becomes `G#`
- The vocabulary is built only from the training split.
- Chords occurring fewer than `min_frequency` times are excluded.
- Special tokens are added separately:
  - `<PAD>`
  - `<START>`
  - `<END>`
  - `<UNK>`

## Data splitting

The dataset is split by `main_genre`, not by song or artist. This prevents
genre leakage between the training, validation, and test sets.

## Next steps

After data preparation, implement:

1. A supervised next-chord LSTM/GRU baseline.
2. A Gymnasium-style chord-progression environment.
3. A reward model trained from 0-5 user ratings.
4. PPO-based RLHF fine-tuning.
5. A Streamlit application for MIDI playback and rating collection.


## File Tree

ChordProgRLHF/
│
├── README.md
├── requirements.txt
├── .gitignore
├── config.yaml
│
├── data/
│   ├── raw/
│   │   └── chordonomicon/
│   │       ├── chordonomicon.csv
│   │       └── dataset_metadata.json
│   │
│   ├── interim/
│   │   └── chordonomicon_clean.csv
│   │
│   ├── processed/
│   │   ├── train.csv
│   │   ├── validation.csv
│   │   ├── test.csv
│   │   └── preparation_report.json
│   │
│   ├── vocab/
│   │   ├── chord_vocabulary.json
│   │   └── transition_matrix.npz
│   │
│   └── feedback/
│       ├── user_ratings.csv
│       └── generated_progressions.csv
│
├── notebooks/
│   ├── 01_explore_chordonomicon.ipynb
│   ├── 02_validate_cleaning_rules.ipynb
│   └── 03_analyse_chord_vocabulary.ipynb
│
├── models/
│   ├── baseline/
│   │   ├── baseline_model.pt
│   │   ├── baseline_config.json
│   │   └── training_history.json
│   │
│   ├── reward_model/
│   │   ├── reward_model.pt
│   │   ├── reward_model_config.json
│   │   └── training_history.json
│   │
│   └── ppo/
│       ├── ppo_policy.zip
│       ├── ppo_value.zip
│       ├── ppo_config.json
│       └── training_logs/
│
├── outputs/
│   ├── midi/
│   │   └── generated_progressions/
│   │       ├── baseline/
│   │       └── rlhf/
│   │
│   ├── figures/
│   │   ├── chord_frequency_distribution.png
│   │   ├── progression_length_distribution.png
│   │   ├── genre_distribution.png
│   │   ├── user_rating_trend.png
│   │   └── model_comparison.png
│   │
│   └── evaluation/
│       ├── baseline_metrics.csv
│       ├── rlhf_metrics.csv
│       ├── reward_model_metrics.csv
│       └── comparison_report.md
│
├── src/
│   ├── __init__.py
│   │
│   ├── config.py
│   ├── utils.py
│   │
│   ├── data/
│   │   ├── __init__.py
│   │   ├── cleaning.py
│   │   ├── download_dataset.py
│   │   ├── load_dataset.py
│   │   ├── preprocess_chordonomicon.py
│   │   ├── build_vocabulary.py
│   │   ├── build_transition_matrix.py
│   │   ├── split_dataset.py
│   │   └── chordonomicon_dataset.py
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── baseline_generator.py
│   │   ├── reward_model.py
│   │   └── policy_network.py
│   │
│   ├── rl/
│   │   ├── __init__.py
│   │   ├── chord_environment.py
│   │   ├── rewards.py
│   │   ├── ppo_trainer.py
│   │   └── train_ppo.py
│   │
│   ├── midi/
│   │   ├── __init__.py
│   │   ├── chord_parser.py
│   │   ├── midi_generator.py
│   │   └── midi_player.py
│   │
│   ├── feedback/
│   │   ├── __init__.py
│   │   ├── feedback_store.py
│   │   ├── train_reward_model.py
│   │   └── update_policy.py
│   │
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── musical_metrics.py
│   │   ├── evaluate_baseline.py
│   │   ├── evaluate_rlhf.py
│   │   └── compare_models.py
│   │
│   └── app/
│       ├── __init__.py
│       └── streamlit_app.py
│
├── scripts/
│   ├── prepare_data.py
│   ├── train_baseline.py
│   ├── train_reward_model.py
│   ├── train_ppo.py
│   ├── generate_progression.py
│   ├── run_evaluation.py
│   └── run_streamlit.sh
│
└── tests/
    ├── __init__.py
    ├── test_cleaning.py
    ├── test_vocabulary.py
    ├── test_transition_matrix.py
    ├── test_chord_environment.py
    ├── test_reward_model.py
    ├── test_midi_generator.py
    └── test_streamlit_app.py


    