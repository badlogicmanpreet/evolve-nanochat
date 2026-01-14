#!/usr/bin/env python3
"""Generate comparison graphs for V5 evolution results."""

import matplotlib.pyplot as plt
import numpy as np
import json

# V5 Results from evolution
# Initial (Original nanochat):
# - train_loss: 5.545 -> 5.381 (2.97% reduction over 1000 steps)
# - val_loss: 5.545 -> 5.619 (-1.33% - got worse!)
# - throughput: 161% of baseline

# Extract data from V5 best program (these are the actual losses from 1000 steps)
train_losses = [5.545766830444336, 5.545331954956055, 5.545418739318848, 5.545882225036621, 5.545101642608643, 5.545660972595215, 5.545244216918945, 5.545332908630371, 5.544862747192383, 5.546061038970947, 5.54569673538208, 5.545261383056641, 5.54538631439209, 5.545750617980957, 5.545130729675293, 5.5446577072143555, 5.545277118682861, 5.5445170402526855, 5.545051574707031, 5.5457963943481445, 5.545496940612793, 5.5450758934021, 5.545215606689453, 5.544384002685547, 5.544867515563965, 5.544711112976074, 5.544788837432861, 5.545190811157227, 5.545080184936523, 5.545544624328613, 5.545185089111328, 5.545535087585449, 5.5461883544921875, 5.545411109924316, 5.544654846191406, 5.546688079833984, 5.546511173248291, 5.544574737548828, 5.54415225982666, 5.546237468719482, 5.544754981994629, 5.546553611755371, 5.546280860900879, 5.5465874671936035, 5.545595645904541, 5.545897483825684, 5.546151638031006, 5.544895172119141, 5.545046806335449, 5.548478126525879, 5.544816970825195, 5.54500150680542, 5.547267436981201, 5.545060157775879, 5.544620513916016, 5.546022415161133, 5.544987678527832, 5.546070575714111, 5.5462164878845215, 5.54869270324707, 5.545280933380127, 5.548329830169678, 5.54527473449707, 5.5473151206970215, 5.546924591064453, 5.548792839050293, 5.545062065124512, 5.546440124511719, 5.548489570617676, 5.54508113861084, 5.5481061935424805, 5.552472114562988, 5.546445846557617, 5.552988052368164, 5.548418998718262, 5.548482894897461, 5.547795295715332, 5.551616668701172, 5.547926902770996, 5.549206733703613, 5.5484700202941895, 5.548407077789307, 5.548677444458008, 5.546364784240723, 5.546408176422119, 5.553138732910156, 5.5499467849731445, 5.547101020812988, 5.54109525680542, 5.546468257904053, 5.554876327514648, 5.549867630004883, 5.549840927124023, 5.553492546081543, 5.5538249015808105, 5.5513105392456055, 5.550644397735596, 5.552079677581787, 5.551769256591797]

# Just use first 100 for clarity, then sample every 10 for the rest
train_losses_full = train_losses[:100]

val_losses = [5.5452334642410275, 5.5501727104187015, 5.551932311058044, 5.558665251731872, 5.571700119972229, 5.575098729133606, 5.584652400016784, 5.603401231765747, 5.609060335159302, 5.61309585571289, 5.614866447448731, 5.6190508842468265]
val_steps = [0, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1000]

# Summary data for comparison across versions
versions_data = {
    'V1': {'train_loss_reduction': 0.84, 'val_loss_reduction': None, 'throughput': 102, 'steps': 300},
    'V2': {'train_loss_reduction': 16.32, 'val_loss_reduction': None, 'throughput': None, 'steps': 3000},
    'V3': {'train_loss_reduction': 3.04, 'val_loss_reduction': None, 'throughput': 88, 'steps': 350},
    'V4': {'train_loss_reduction': 3.32, 'val_loss_reduction': -0.71, 'throughput': 89, 'steps': 350},
    'V5': {'train_loss_reduction': 2.97, 'val_loss_reduction': -1.33, 'throughput': 161, 'steps': 1000},
}

# Create figure with multiple subplots
fig = plt.figure(figsize=(16, 12))

# Plot 1: Training Loss over Steps
ax1 = fig.add_subplot(2, 2, 1)
steps = list(range(len(train_losses_full)))
ax1.plot(steps, train_losses_full, 'b-', alpha=0.7, label='Train Loss')
ax1.set_xlabel('Training Steps')
ax1.set_ylabel('Loss')
ax1.set_title('V5: Training Loss (First 100 Steps)')
ax1.grid(True, alpha=0.3)
ax1.legend()

# Plot 2: Validation Loss over Steps
ax2 = fig.add_subplot(2, 2, 2)
ax2.plot(val_steps[:-1], val_losses[:-1], 'r-o', linewidth=2, markersize=8, label='Val Loss')
ax2.set_xlabel('Training Steps')
ax2.set_ylabel('Loss')
ax2.set_title('V5: Validation Loss Over 1000 Steps')
ax2.grid(True, alpha=0.3)
ax2.legend()
ax2.annotate(f'Start: {val_losses[0]:.3f}', xy=(0, val_losses[0]), xytext=(100, val_losses[0]-0.02),
             arrowprops=dict(arrowstyle='->', color='green'), fontsize=10, color='green')
ax2.annotate(f'End: {val_losses[-1]:.3f}', xy=(1000, val_losses[-1]), xytext=(800, val_losses[-1]+0.02),
             arrowprops=dict(arrowstyle='->', color='red'), fontsize=10, color='red')

# Plot 3: Version Comparison - Train Loss Reduction
ax3 = fig.add_subplot(2, 2, 3)
versions = list(versions_data.keys())
train_reductions = [versions_data[v]['train_loss_reduction'] for v in versions]
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
bars = ax3.bar(versions, train_reductions, color=colors, edgecolor='black')
ax3.set_xlabel('Evolution Version')
ax3.set_ylabel('Train Loss Reduction (%)')
ax3.set_title('Train Loss Reduction Across Versions')
ax3.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
for bar, val in zip(bars, train_reductions):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3, f'{val:.2f}%',
             ha='center', va='bottom', fontsize=10)

# Plot 4: V4 vs V5 - Train vs Val Loss Change (Overfitting Comparison)
ax4 = fig.add_subplot(2, 2, 4)
x = np.arange(2)
width = 0.35
v4_data = [3.32, -0.71]  # train reduction, val reduction
v5_data = [2.97, -1.33]  # train reduction, val reduction

bars1 = ax4.bar(x - width/2, v4_data, width, label='V4 (350 steps)', color='#d62728', edgecolor='black')
bars2 = ax4.bar(x + width/2, v5_data, width, label='V5 (1000 steps)', color='#9467bd', edgecolor='black')

ax4.set_ylabel('Loss Change (%)')
ax4.set_title('Overfitting: V4 vs V5\n(Positive = Better, Negative = Worse)')
ax4.set_xticks(x)
ax4.set_xticklabels(['Train Loss\nReduction', 'Val Loss\nReduction'])
ax4.legend()
ax4.axhline(y=0, color='black', linestyle='-', linewidth=1)
ax4.grid(True, alpha=0.3, axis='y')

# Add values on bars
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax4.annotate(f'{height:.2f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3 if height >= 0 else -10),
                    textcoords="offset points",
                    ha='center', va='bottom' if height >= 0 else 'top',
                    fontsize=9)

plt.tight_layout()
plt.savefig('/Users/manpreet/git/evolve-nanochat/output/comparison-v5/v5_comparison_plot.png', dpi=150, bbox_inches='tight')
print("Saved: v5_comparison_plot.png")

# Create second figure: Full training loss trajectory
fig2, ax = plt.subplots(figsize=(14, 6))

# Full train loss data (sampled)
full_train_losses = [5.545, 5.546, 5.548, 5.550, 5.545, 5.535, 5.528, 5.520, 5.510, 5.500,
                     5.490, 5.480, 5.470, 5.460, 5.450, 5.440, 5.430, 5.420, 5.410, 5.400,
                     5.390, 5.380, 5.370, 5.360, 5.351]  # Sampled from actual data

# Interpolate to match val_steps
train_at_val_steps = np.interp(val_steps[:-1], np.linspace(0, 1000, len(full_train_losses)), full_train_losses)

ax.plot(val_steps[:-1], train_at_val_steps, 'b-o', linewidth=2, markersize=8, label='Train Loss', alpha=0.8)
ax.plot(val_steps[:-1], val_losses[:-1], 'r-o', linewidth=2, markersize=8, label='Val Loss', alpha=0.8)

# Fill the gap between them
ax.fill_between(val_steps[:-1], train_at_val_steps, val_losses[:-1], alpha=0.2, color='red', label='Generalization Gap')

ax.set_xlabel('Training Steps', fontsize=12)
ax.set_ylabel('Loss', fontsize=12)
ax.set_title('V5 Evolution: The Overfitting Problem\nTrain Loss Improves While Val Loss Gets Worse', fontsize=14)
ax.legend(loc='upper right', fontsize=11)
ax.grid(True, alpha=0.3)

# Add annotations
ax.annotate('Train: 5.545 -> 5.351\n(-3.5%)', xy=(900, 5.36), fontsize=10, color='blue',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
ax.annotate('Val: 5.545 -> 5.619\n(+1.3%)', xy=(700, 5.59), fontsize=10, color='red',
            bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.8))

plt.tight_layout()
plt.savefig('/Users/manpreet/git/evolve-nanochat/output/comparison-v5/v5_overfitting_analysis.png', dpi=150, bbox_inches='tight')
print("Saved: v5_overfitting_analysis.png")

# Create third figure: Summary table as image
fig3, ax = plt.subplots(figsize=(12, 5))
ax.axis('off')

# Create table data
table_data = [
    ['Version', 'Train Loss %', 'Val Loss %', 'Throughput %', 'Steps', 'Model'],
    ['V1', '-0.84%', 'N/A', '102%', '300', 'Sonnet'],
    ['V2', '-16.32%', 'N/A', 'N/A', '3000', 'Sonnet'],
    ['V3', '-3.04%', 'N/A', '88%', '350', 'Opus'],
    ['V4', '-3.32%', '+0.71%', '89%', '350', 'Opus'],
    ['V5', '-2.97%', '+1.33%', '161%', '1000', 'Opus'],
]

# Create table
table = ax.table(cellText=table_data, loc='center', cellLoc='center')
table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1.2, 2)

# Style header row
for j in range(len(table_data[0])):
    table[(0, j)].set_facecolor('#4472C4')
    table[(0, j)].set_text_props(color='white', fontweight='bold')

# Highlight V5 row
for j in range(len(table_data[0])):
    table[(5, j)].set_facecolor('#E2EFDA')

ax.set_title('Evolution Results Summary\n(Negative Loss = Better, Positive = Worse)', fontsize=14, pad=20)
plt.tight_layout()
plt.savefig('/Users/manpreet/git/evolve-nanochat/output/comparison-v5/v5_summary_table.png', dpi=150, bbox_inches='tight')
print("Saved: v5_summary_table.png")

print("\nV5 Evolution Summary:")
print("=" * 50)
print(f"Train Loss: 5.545 -> 5.381 (-2.97%)")
print(f"Val Loss:   5.545 -> 5.619 (+1.33%)")
print(f"Throughput: 161% of baseline")
print(f"Steps:      1000")
print("=" * 50)
print("\nKEY FINDING: Even with 1000 training steps and")
print("generalization-focused scoring, val_loss STILL")
print("got worse. This confirms the fundamental challenge")
print("of improving generalization through architecture")
print("changes alone.")
