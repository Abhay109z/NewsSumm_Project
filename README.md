# NewsSumm Internship Project

## Structure
- data/: dataset files
- docs/: reports, specs, benchmark notes, plots
- models/: novel model code and outputs
- scripts/: training, plotting, analysis
- configs/: experiment configs
- results/: generated tables
- phase_1_dataset_setup/, phase_2_baseline_models/, phase_3_evaluation_framework/, phase_4_novel_model/, phase_5_benchmark_reporting/, phase_6_engineering_reproducibility/

## Run
- Phase 3 evaluation:
  - python -m phase_3_evaluation_framework.evaluate_newssumm
- Plot benchmarks:
  - python scripts/plot_benchmarks.py
- Baseline training:
  - python phase_4_novel_model/train_primeraled_longt5.py --model_key led
- LLM LoRA training:
  - python scripts/train_llm_lora.py --base_model meta-llama/Llama-2-7b-hf
- Novel model training:
  - python phase_4_novel_model/train_novel_model.py
