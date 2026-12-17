"""Run preprocessing, classical evaluation and neural training in order."""
import subprocess,sys
commands=[[sys.executable,'preprocess.py'],[sys.executable,'evaluation.py'],[sys.executable,'neural_models.py']]
for cmd in commands:
    print('\n>>>',' '.join(cmd),flush=True); subprocess.run(cmd,check=True)
print('\nCore pipeline completed. Run bert_model.py separately (prefer a GPU/Colab).')
