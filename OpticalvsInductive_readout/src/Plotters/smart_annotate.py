import numpy as np

def smart_annotate(ax, x, y, text, color='black', fontsize=12):

    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()

    # Horizontal placement
    if x > 0.75 * xmax:
        dx = -45
        ha = 'right'
    else:
        dx = 10
        ha = 'left'

    if y > np.sqrt(ymin * ymax):   # good for log scale
        dy = -15
        va = 'top'
    else:
        dy = 10
        va = 'bottom'

    ax.annotate(text, (x, y), textcoords="offset points", xytext=(dx, dy), fontsize=fontsize, color=color, ha=ha, va=va, 
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.75, pad=1.5), 
                arrowprops=dict(arrowstyle='-', color=color, lw=0.8, alpha=0.7))
