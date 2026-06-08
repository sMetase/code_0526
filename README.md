# Re2Comp


## Introduction of this repository

This repository provides the implementation and data pipeline of Re2Comp. It contains the following contents:

```
.
├── model                     # Re2Comp Model
└── util                      # Utility functions (metrics, config, data loading)
```

## Run Re2Comp

### Environmental Requirement


1. Install Requirements
```bash
pip install -r requirements.txt
```


2. Install Flash Attention
Note: Ensure you download the wheel compatible with your specific CUDA/Torch version.
The example below assumes the file is present locally.
```
pip install ./flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
```

### For evaluation

**Step 2: Prepare Data**

Download public datasets (e.g., NQ, TriviaQA).

**Step 2: Run Inference**

Configure and run the inference script.

```
python -m eval.py
```

## License
This project is licensed under the MIT License.

## Acknowledgments

We would like to express our gratitude to the authors of **SeleCom** for making their code publicly available. Parts of our implementation integrate components from their open-source codebase (https://github.com/yhliu7458/SeleCom).








  

