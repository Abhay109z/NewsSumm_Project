# NewsSumm Benchmark

## Baselines
Scores are produced by phase_3_evaluation_framework/evaluate_newssumm.py and saved to phase_5_benchmark_reporting/newssumm_baselines_scores.csv. Use scripts/plot_benchmarks.py to generate bar charts for ROUGE‑1/2/L and BERTScore.

## Best Models
Highlight best and second‑best models per metric from the CSV and include plots under docs/plots/.

## Error Analysis
Sample 100 clusters across the test split. Categorize errors into missing event, wrong entity, hallucination, redundancy, coherence. Summaries can be generated via the inference script or model‑specific runners.

## Paper Draft Sections
- Experimental Setup
- Baselines
- Proposed Model
- Results and Discussion
