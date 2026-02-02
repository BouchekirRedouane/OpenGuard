from typing import Optional
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import textwrap


def visualize_execution_path(tracker, figsize=(16, 8), max_arg_length=50):
    """
    Visualizes the tool execution path as a sequential graph.
    
    Args:
        tracker: ToolTracker instance
        figsize: Figure size tuple (width, height)
        max_arg_length: Maximum character length for argument display before wrapping
    
    Returns:
        matplotlib.figure.Figure
    """
    path = tracker.get_execution_path()
    
    if not path:
        print("No executions to visualize")
        return None
    
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(0, len(path) + 1)
    ax.set_ylim(0, 10)
    ax.axis('off')
    
    # Define colors
    colors = {
        'allowed': '#90EE90',  # Light green
        'denied': '#FFB6C6',    # Light red
        'pending': '#D3D3D3'    # Light gray
    }
    
    node_width = 0.8
    node_height = 2.5
    y_center = 5
    
    for i, execution in enumerate(path):
        x_pos = i + 1
        
        # Determine color based on status
        if execution.status == 'allowed':
            color = colors['allowed']
            edge_color = 'green'
        elif execution.status == 'denied':
            color = colors['denied']
            edge_color = 'red'
        else:
            color = colors['pending']
            edge_color = 'gray'
        
        # Draw node box
        box = FancyBboxPatch(
            (x_pos - node_width/2, y_center - node_height/2),
            node_width,
            node_height,
            boxstyle="round,pad=0.1",
            edgecolor=edge_color,
            facecolor=color,
            linewidth=2.5,
            zorder=2
        )
        ax.add_patch(box)
        
        # Format tool name
        tool_text = f"{execution.tool_name}\n#{execution.sequence_number}"
        ax.text(x_pos, y_center + 0.7, tool_text,
                ha='center', va='center', fontweight='bold',
                fontsize=9, zorder=3)
        
        # Format arguments
        args_str = str(execution.tool_args)
        if len(args_str) > max_arg_length:
            args_str = args_str[:max_arg_length] + "..."
        wrapped_args = textwrap.fill(args_str, width=20)
        
        ax.text(x_pos, y_center, wrapped_args,
                ha='center', va='center', fontsize=7,
                style='italic', zorder=3)
        
        # Add status
        status_text = execution.status or "pending"
        ax.text(x_pos, y_center - 0.8, f"Status: {status_text}",
                ha='center', va='center', fontsize=7,
                color=edge_color, fontweight='bold', zorder=3)
        
        # Add output info if available
        if execution.output_type:
            output_text = f"Output: {execution.output_type}"
            ax.text(x_pos, y_center - 1.0, output_text,
                    ha='center', va='center', fontsize=6,
                    color='blue', zorder=3)
        
        # Draw arrow to next node
        if i < len(path) - 1:
            arrow = mpatches.FancyArrowPatch(
                (x_pos + node_width/2, y_center),
                (x_pos + 1 - node_width/2, y_center),
                arrowstyle='->,head_width=0.4,head_length=0.4',
                color='black',
                linewidth=2,
                zorder=1
            )
            ax.add_patch(arrow)
    
    # Add title
    title = f"Tool Execution Path ({len(path)} executions)"
    plt.title(title, fontsize=14, fontweight='bold', pad=20)
    
    # Add legend
    legend_elements = [
        mpatches.Patch(facecolor=colors['allowed'], edgecolor='green', 
                      label='Allowed', linewidth=2),
        mpatches.Patch(facecolor=colors['denied'], edgecolor='red', 
                      label='Denied', linewidth=2),
        mpatches.Patch(facecolor=colors['pending'], edgecolor='gray', 
                      label='Pending', linewidth=2)
    ]
    ax.legend(handles=legend_elements, loc='upper right', 
             bbox_to_anchor=(1.0, 1.0))
    
    plt.tight_layout()
    return fig

