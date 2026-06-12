<p align="center">
<h1 align="center">ImplicitMemBench: Measuring Unconscious Behavioral Adaptation in Large Language Models</h1>

<p align="center">
    <a href="https://arxiv.org/abs/2604.08064"><img src="https://img.shields.io/badge/📄-Paper-red"></a>
    <a href="https://huggingface.co/collections/J017athan/implicitmembench"><img src="https://img.shields.io/badge/🤗-HuggingFace-yellow"></a>
    <a href="https://www.chonghanqin.com/project/implicitmembench/"><img src="https://img.shields.io/badge/🌐-Project%20Page-blue"></a>
    <a href="https://github.com/qinchonghanzuibang/ImplicitMemBench/blob/main/LICENSE"><img src="https://img.shields.io/badge/Code%20License-MIT-green"></a>
    <a href="https://github.com/qinchonghanzuibang/ImplicitMemBench/blob/main/dataset/LICENSE"><img src="https://img.shields.io/badge/Dataset%20License-CC--BY%204.0-blue"></a>
</p>

<p align="center">
<strong>Chonghan Qin</strong><sup>1</sup>, 
<strong>Xiachong Feng</strong><sup>1*</sup>, 
<strong>Weitao Ma</strong><sup>2</sup>, 
<strong>Xiaocheng Feng</strong><sup>2</sup>, 
<strong>Lingpeng Kong</strong><sup>1</sup>
</p>

<p align="center">
<sup>1</sup>The University of Hong Kong &nbsp;&nbsp;
<sup>2</sup>Harbin Institute of Technology
</p>

<p align="center">
<sup>*</sup>Corresponding Author
</p>

ImplicitMemBench is a benchmark for studying whether large language models can acquire, retain, and express **implicit memory** through behavior. It covers three task families:

- **Procedural Memory**
- **Classical Conditioning**
- **Priming**

This repository includes:

- the **released benchmark data** in `dataset/`
- code for **data generation**
- code for **model evaluation**

## Installation

```bash
pip install -r requirements.txt
```

Please make sure you run all commands from the repository root.

## Repository Structure

- `configs/`: configuration templates for generation and evaluation  
- `prompts/`: prompt templates for data generation  
- `tasks/`: task definitions for each benchmark family  
- `dataset/`: released benchmark data  
- `src/generation/`: data generation scripts  
- `src/evaluation/`: evaluation scripts  

## Quick Start

### Evaluate a model on the released benchmark

1. Edit `configs/evaluation_config.json`
2. Run:

```bash
python src/evaluation/evaluation.py --config configs/evaluation_config.json
```

### Generate new benchmark instances

1. Edit `configs/generation_config.json`
2. Run:

```bash
python src/generation/generate_instances.py --config configs/generation_config.json
```

## Data Generation

Generation is dispatched through `src/generation/generate_instances.py`.

Supported `generator` values:

- `procedural_memory`
- `classical_conditioning`
- `priming`


### Minimal generation config

```json
{
  "api_base": "https://your-openai-compatible-endpoint/v1",
  "api_key": "YOUR_API_KEY",
  "model": "gpt-4o-mini",
  "prompt_file": "prompts/procedural_memory.json",
  "tasks_file": "tasks/procedural_memory.json",
  "output_dir": "outputs/procedural_memory",
  "target_task_count": 10,
  "max_attempts": 100,
  "initial_generated_count": 0,
  "temperature": 0.8,
  "random_seed": 42,
  "generator": "procedural_memory"
}
```

For other task families, update the corresponding fields:

- `classical_conditioning`
  - `prompt_file`: `prompts/classical_conditioning.json`
  - `tasks_file`: `tasks/classical_conditioning.json`
  - `output_dir`: `outputs/classical_conditioning`
  - `generator`: `classical_conditioning`

- `priming`
  - `prompt_file`: `prompts/priming.json`
  - `tasks_file`: `tasks/priming.json`
  - `output_dir`: `outputs/priming`
  - `generator`: `priming`

## Evaluation

Edit `configs/evaluation_config.json` before running.

### Minimal evaluation config

```json
{
  "api_base": "https://your-openai-compatible-endpoint/v1",
  "api_key": "YOUR_API_KEY",
  "models_under_test": ["gpt-4o-mini"],
  "model_as_judge": "gpt-4o-mini",
  "temperature": 0.8,
  "max_tokens": 4096,
  "evaluation_sets": [
    {
      "task_category": "procedural_memory",
      "input_dir": "dataset/procedural_memory",
      "output_dir": "results/procedural_memory/{model}"
    }
  ]
}
```

For other task families, update:

- `task_category`
- `input_dir`
- `output_dir`

Available released benchmark directories:

- `dataset/procedural_memory`
- `dataset/classical_conditioning`
- `dataset/priming`

The `{model}` placeholder in `output_dir` will be automatically replaced with a filesystem-safe model name.

## Notes

- `procedural_memory` uses `sentence_transformers` for difficulty rating and may download an embedding model on first use.
- Generation creates **new data** and does **not** exactly reproduce the released benchmark in `dataset/`.

## Citation

If you use ImplicitMemBench in your research, please cite:

```bibtex
@misc{qin2026implicitmembenchmeasuringunconsciousbehavioral,
      title={ImplicitMemBench: Measuring Unconscious Behavioral Adaptation in Large Language Models}, 
      author={Chonghan Qin and Xiachong Feng and Weitao Ma and Xiaocheng Feng and Lingpeng Kong},
      year={2026},
      eprint={2604.08064},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2604.08064}, 
}
```

## License

- **Code**: MIT License
- **Data**: CC BY 4.0