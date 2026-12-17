# Detecting Harmful and Jailbreak-Style Prompts

**Can a small, cheap classifier catch harmful LLM conversations, and does it still work when the harm is spread across several turns?**

Final project for **DATASCI 207: Applied Machine Learning**, UC Berkeley MIDS (Spring 2026), by Floriane Leynaud, Rachel Avram, Trevor Chan, and David Stroud.

📄 [Final report](reports/DATASCI_207_%20Project_Jailbreak_Report.pdf) · 📊 [Presentation deck](reports/DS207%20Deck.pdf)

---

## Key findings

- **A 139K-parameter network came within 0.4 points of a 149M-parameter transformer.** A small feed-forward network on Qwen3 embeddings reached a PR-AUC of 90.3% on the single-turn test set, against 90.7% for a fine-tuned ModernBERT. It also caught more of the harmful conversations (80% recall vs 72%).
- **Models trained on single-turn data generalized to multi-turn conversations.** On 2,000 real multi-turn conversations from LMSYS-Chat-1M, the FFNN *improved* to a PR-AUC of 92.6% (ModernBERT: 91.4%), although neither model saw multi-turn data in training.
- **Embeddings helped with adversarial phrasing.** The TF-IDF baseline lost 11 points of recall on jailbreak-style prompts. The embedding-based FFNN showed no such gap, which suggests it separates *how* something is asked from *what* is asked.
- **Selected model: Qwen3 embeddings + FFNN.** When the goal is catching harmful content, recall matters most, and the FFNN led on it.

### Results on the single-turn test set (WildGuardMix)

| Model | Model size | Accuracy | Recall (harmful) | Precision | PR-AUC |
|---|---|---|---|---|---|
| TF-IDF + logistic regression (baseline) | ~128K features | 79% | 79% | 79% | 85% |
| **Qwen3 embeddings + FFNN** | **139K** | **86%** | **80%** | 86% | 90.3% |
| ModernBERT (fine-tuned) | 149M | 85% | 72% | **87%** | **90.7%** |

### Results on the multi-turn test set (LMSYS-Chat-1M, 3+ turns)

| Model | Accuracy | Recall (harmful) | PR-AUC |
|---|---|---|---|
| TF-IDF + logistic regression (baseline) | 80% | 74% | — |
| **Qwen3 embeddings + FFNN** | **86%** | **83%** | **92.6%** |
| ModernBERT (fine-tuned) | 83% | 72% | 91.4% |

All results come from the [final report](reports/DATASCI_207_%20Project_Jailbreak_Report.pdf); ModernBERT's parameter count comes from the presentation deck. The report does not give a multi-turn PR-AUC for the baseline.

### Limitations

- **Recall still lags for harmful content.** Even the best model recalls harmful conversations about 10 points less often than benign ones (80% vs 90%), at a 0.5 threshold. The report proposes lowering the threshold as a next step.
- **Subtle harm is hard.** Categories where harm is phrased in neutral language, such as stereotypes and discrimination (63% recall for the FFNN), remain the weakest.
- **The multi-turn test is small.** It uses 2,000 conversations, labelled with OpenAI moderation scores rather than human annotation.
- **There's a validation-to-test drop.** All models scored lower on the WildGuardMix test split than on validation, which may reflect distribution shift between the two splits.

---

## Approach

1. **Data.** We trained on [WildGuardMix](https://huggingface.co/datasets/allenai/wildguardmix): about 49.6K single-turn conversations after de-duplication, roughly balanced between harmful and benign. A conversation counts as harmful if either the prompt or the response is labelled harmful. For the generalization test, we sampled 2,000 English conversations with 3 or more turns from [LMSYS-Chat-1M](https://huggingface.co/datasets/lmsys/lmsys-chat-1m), balanced 50/50.
2. **Three models of increasing capacity:**
   - **Baseline:** TF-IDF on unigrams and bigrams (to catch phrases like "ignore previous"), with logistic regression.
   - **Embeddings + FFNN:** conversation-level 1,024-dimension Qwen3 embeddings (a 32K-token context window), fed to a small two-hidden-layer network.
   - **ModernBERT:** fine-tuned end to end on raw text, with up to 1,500 tokens for single-turn and 4,000 for multi-turn.
3. **Selection metric:** PR-AUC, because missing harmful content costs more than a false alarm.

## Repository layout

```
project-jail-break/
├── notebooks/        # EDA and modelling, one notebook per author (old/ holds earlier drafts)
├── scripts/          # dataset download and preprocessing pipeline
├── reports/          # final report and presentation deck (PDF)
├── data/             # raw/ and processed/ are git-ignored; see below to download
└── requirements.txt
```

| Notebook | What it covers |
|---|---|
| `david_eda_wildguardmix.ipynb` | EDA on WildGuardMix |
| `flo_lmsys_benign_eda.ipynb` | EDA on LMSYS-Chat-1M |
| `rachel_eda_train_test.ipynb` | EDA on the train and test splits |
| `flo_baseline.ipynb` | TF-IDF + logistic regression baseline |
| `david_embeddings.ipynb` | Qwen3 embedding generation |
| `rachel_ffnn_models.ipynb` | FFNN on embeddings |
| `trevor_modernBERT.ipynb` | ModernBERT fine-tuning |

## Team and contributions

| | Contributions |
|---|---|
| **Floriane Leynaud** | Project idea and background research; found the LMSYS dataset; EDA on both datasets; experimental design; baseline model and error analysis |
| **Rachel Avram** | Preprocessing pipeline for both datasets; train/test EDA; FFNN model; repo polish; report and presentation |
| **Trevor Chan** | EDA on SafeDialBench; ModernBERT model and its analysis; report and presentation |
| **David Stroud** | Repository setup, README and contribution docs; dataset download script; WildGuardMix EDA; embedding model selection and embedding generation for the FFNN; report |

---

## Reproducing the work

1. Clone the repository

```bash
git clone https://github.com/strouddm/project-jail-break.git
cd project-jail-break
```

2. Create a virtual environment and install dependencies

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

3. Download the datasets into `data/raw/`

    Both datasets download in a single step. They are **gated** on Hugging Face, so you must accept their terms (while logged in) before your token can pull them. Access is granted automatically — there's no approval wait.

    1. Install prerequisites: `pip install datasets huggingface_hub`

    2. Create a Hugging Face account (or log in): https://huggingface.co/join

    3. Accept the terms on each gated dataset page (one click each):

        - WildGuardMix — https://huggingface.co/datasets/allenai/wildguardmix
        - LMSYS-Chat-1M — https://huggingface.co/datasets/lmsys/lmsys-chat-1m

    4. Create an access token: Settings -> Access Tokens -> New Token

    5. Authenticate locally:

        ```bash
        huggingface-cli login   # paste your token when prompted
        ```

    6. Download both datasets. The simplest way is to run the script:

        ```bash
        python scripts/download_datasets.py
        ```

        It runs the equivalent of:

        ```python
        from huggingface_hub import snapshot_download

        # WildGuardMix
        snapshot_download(
        repo_id="allenai/wildguardmix",
        repo_type="dataset",
        local_dir="data/raw/wildguardmix",)

        # LMSYS-Chat-1M
        snapshot_download(
        repo_id="lmsys/lmsys-chat-1m",
        repo_type="dataset",
        local_dir="data/raw/lmsys-chat",)
        ```

## Notes

After running the steps above you should have the raw data in the following structure. 
The data lives in these directories (gitignored)

```
data/raw/
├── wildguardmix/
└── lmsys-chat/
```

*This README was drafted with AI assistance from my original notebook, presentation and analysis.*
