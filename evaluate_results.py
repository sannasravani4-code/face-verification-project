import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

df = pd.read_csv('results/verification_results.csv')

# Drop any rows where prediction failed (should be none, but just in case)
df_clean = df.dropna(subset=['predicted_label'])

y_true = df_clean['true_label']
y_pred = df_clean['predicted_label']

accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)
cm = confusion_matrix(y_true, y_pred)

print(f"Total pairs evaluated: {len(df_clean)}")
print(f"Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"Confusion Matrix:\n{cm}")

# Save summary to a file too
with open('results/summary.txt', 'w') as f:
    f.write(f"Total pairs evaluated: {len(df_clean)}\n")
    f.write(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)\n")
    f.write(f"Precision: {precision:.4f}\n")
    f.write(f"Recall: {recall:.4f}\n")
    f.write(f"F1 Score: {f1:.4f}\n")
    f.write(f"Confusion Matrix:\n{cm}\n")

print("\nSummary saved to results/summary.txt")