import matplotlib.pyplot as plt
import numpy as np

# Data for R2 scores with same labels
labels = ['Ridge Base', 'Ridge Polynomial', 'Ridge Modified']
x_points = np.arange(len(labels))

r2_values = [0.617, 0.731, 0.630]
r3_values = [0.617, 0.731, 0.678]

# Create figure with two subplots
fig, axes = plt.subplots(1, 2, figsize=(12, 6))

# Plot Avg R2 Scores - only showing diverging part
axes[0].plot(x_points, r2_values, marker='o', linestyle='-', color='skyblue', label='filtered')
# Only plot the last segment of k-fold line
axes[0].plot(x_points[1:], r3_values[1:], marker='s', linestyle='--', color='navy', label='k-fold')

axes[0].set_title('Avg R2 Scores Comparison')
axes[0].set_ylim(0, 1)
axes[0].set_ylabel('Score')
axes[0].set_xticks(x_points)
axes[0].set_xticklabels(labels)
axes[0].legend()

# Add value labels
for i, v1 in enumerate(r2_values):
    axes[0].text(i, v1 + 0.01, f"{v1:.3f}", ha='center', va='bottom', color='skyblue')
# Only add k-fold label for diverging point
axes[0].text(2, r3_values[2] + 0.01, f"{r3_values[2]:.3f}", ha='center', va='bottom', color='navy')

# Plot Avg Accuracy Scores
acc_labels = ['Random Forest', 'Random Forest k-fold']
acc_values = [0.624, 0.613]
axes[1].plot(acc_labels, acc_values, marker='o', linestyle='-', color='lightgreen')
axes[1].set_title('Avg Accuracy Scores')
axes[1].set_ylim(0, 1)
for i, v in enumerate(acc_values):
    axes[1].text(i, v + 0.01, f"{v:.3f}", ha='center', va='bottom')

plt.tight_layout()
plt.show()
