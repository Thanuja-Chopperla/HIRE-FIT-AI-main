import matplotlib.pyplot as plt
import numpy as np

# Accuracy values
algorithms = ['SVM', 'Logistic\nRegression', 'Combined\n(SVM+LR)']
accuracies = [77.67, 76.51, 76.51]  # nee actual values ikkada petu mawa

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('HireFit AI - Algorithm Performance', fontsize=16, fontweight='bold', y=1.02)

# Graph 1 — Bar Chart
colors = ['#6366f1', '#8b5cf6', '#22c55e']
bars = axes[0].bar(algorithms, accuracies, color=colors, width=0.5, edgecolor='white', linewidth=1.5)
axes[0].set_title('Algorithm Accuracy Comparison', fontweight='bold', fontsize=13)
axes[0].set_ylabel('Accuracy (%)', fontsize=12)
axes[0].set_ylim(0, 100)
axes[0].axhline(y=80, color='red', linestyle='--', linewidth=1.5, label='80% Target')
axes[0].legend()
for bar, acc in zip(bars, accuracies):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{acc}%', ha='center', va='bottom', fontweight='bold', fontsize=12)
axes[0].set_facecolor('#f8f9ff')
axes[0].grid(axis='y', alpha=0.3)

# Graph 2 — Per Class Accuracy (F1 Score)
classes = ['Backend\nDeveloper', 'Data\nAnalyst', 'DevOps\nEngineer',
           'Frontend\nDeveloper', 'ML\nEngineer', 'Software\nEngineer']

# Nee actual f1 scores ikkada petu
svm_f1 = [0.26, 0.83, 0.75, 0.71, 0.72, 0.84]
lr_f1  = [0.07, 0.78, 0.75, 0.67, 0.61, 0.78]

x = np.arange(len(classes))
width = 0.35
axes[1].bar(x - width/2, svm_f1, width, label='SVM', color='#6366f1', alpha=0.85)
axes[1].bar(x + width/2, lr_f1,  width, label='Logistic Regression', color='#8b5cf6', alpha=0.85)
axes[1].set_title('F1 Score per Role', fontweight='bold', fontsize=13)
axes[1].set_ylabel('F1 Score', fontsize=12)
axes[1].set_xticks(x)
axes[1].set_xticklabels(classes, fontsize=9)
axes[1].set_ylim(0, 1.1)
axes[1].legend()
axes[1].set_facecolor('#f8f9ff')
axes[1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('accuracy_graph.png', dpi=150, bbox_inches='tight')
plt.show()
print("Graph saved: accuracy_graph.png")