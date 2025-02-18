import matplotlib.pyplot as plt

# Data for R2 scores
r2_labels = ['Model 1', 'Model 2', 'Model 3']
r2_values = [0.6776821791127904, 0.73192, 0.617]

# Data for Accuracy scores
acc_labels = ['Model 1', 'Model 2']
acc_values = [0.61337, 0.6246417192906327]

# Create a figure with two subplots
fig, axes = plt.subplots(1, 2, figsize=(12, 6))

# Plot Avg R2 Scores using a line plot
axes[0].plot(r2_labels, r2_values, marker='o', linestyle='-', color='skyblue')
axes[0].set_title('Avg R2 Scores')
axes[0].set_ylim(0, 1)
axes[0].set_ylabel('Score')
for i, v in enumerate(r2_values):
    axes[0].text(i, v + 0.01, f"{v:.3f}", ha='center', va='bottom')

# Plot Avg Accuracy Scores using a line plot
axes[1].plot(acc_labels, acc_values, marker='o', linestyle='-', color='lightgreen')
axes[1].set_title('Avg Accuracy Scores')
axes[1].set_ylim(0, 1)
for i, v in enumerate(acc_values):
    axes[1].text(i, v + 0.01, f"{v:.3f}", ha='center', va='bottom')

plt.tight_layout()
plt.show()
