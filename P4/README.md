# P4 - Evaluation

This folder contains code and results for evaluating
our baseball pitch prediction model.

## Files
- evaluate.py - Calculates accuracy, log loss, and confusion matrix.
- sample_predictions.csv - Sample data for testing.
- dev_results.txt - Full development dataset evaluation results.

## How to Run
python3 P4/evaluate.py P4/dev_full_model.csv

## Development Results

Total pitches: 107,233

| Metric | Baseline | Full Model |
|---|---:|---:|
| Accuracy | 57.10% | 57.35% |
| Log Loss | 0.9780 | 0.9462 |

The full model improves accuracy by 0.25 percentage
points and reduces log loss by approximately 3.3%.

The model predicts fastballs most accurately but
struggles with less common pitch categories.

## Limitations
The planned comparison with and without previous
pitch information was not performed.

## Next Steps
Evaluate the final held-out test dataset.
