
import matplotlib.pyplot as plt
import numpy as np

# Data for R2 scores with same labels
labels = ['Ridge Base', 'Ridge Polynomial', 'Ridge Modified', 'Stacking with Polynomial Features']
x_points = np.arange(len(labels))

r3_values = [0.617, 0.731, 0.678, 0.7960]

# Create figure with two subplots
fig, axes = plt.subplots(1, 2, figsize=(12, 6))

# Plot Avg R2 Scores - only showing diverging part
# Only plot the last segment of k-fold line
axes[0].plot(labels, r3_values, marker='s', linestyle='--', color='navy', label='k-fold')
axes[0].set_title('Avg R2 Scores Comparison')
axes[0].set_ylim(0, 1)
axes[0].set_ylabel('Score')

# Add value labels for all points
for i, v in enumerate(r3_values):
    axes[0].text(i, v + 0.01, f"{v:.3f}", ha='center', va='bottom', color='navy')

# Plot Avg Accuracy Scores
acc_labels = ['Random Forest', 'Random Forest k-fold', 'Stacking with Polynomial Features']
acc_values = [0.624, 0.613, 0.7761]
axes[1].plot(acc_labels, acc_values, marker='o', linestyle='-', color='lightgreen')
axes[1].set_title('Avg Accuracy Scores')
axes[1].set_ylim(0, 1)
for i, v in enumerate(acc_values):
    axes[1].text(i, v + 0.01, f"{v:.3f}", ha='center', va='bottom')

plt.tight_layout()
plt.show()
