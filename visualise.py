#!/usr/bin/env python3
"""
Jacobi Method Performance Visualization Tool
Generates comprehensive plots for sequential vs parallel computing analysis
With Magma Theme
"""

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
import pandas as pd
import numpy as np
import os
import re
from pathlib import Path

def parse_comprehensive_output(filename):
    """Parse Jacobi output and extract ALL performance data comprehensively"""
    with open(filename, 'r') as f:
        content = f.read()
    
    data = {
        # Performance comparison data (100x100 detailed analysis)
        'methods': [],
        'execution_times': [],
        'iterations': [],
        'speedups': [],
        'efficiencies': [],
        'omega_values': [],
        'residuals': [],
        
        # Strong scaling data (all matrix sizes)
        'scaling_data': [],  # List of dicts with size, threads, time, speedup, efficiency, iterations
        
        # Serial baseline data
        'serial_data': [],  # List of dicts with size, time, iterations
        
        # Sparse optimization data
        'sparse_data': {}
    }
    
    # Parse performance comparison summary (100x100 matrix)
    if "PERFORMANCE COMPARISON SUMMARY" in content:
        lines = content.split('\n')
        in_table = False
        for line in lines:
            if "PERFORMANCE COMPARISON SUMMARY" in line:
                in_table = True
                continue
            if in_table and "------" in line:
                continue
            if in_table and line.strip() and not line.startswith('='):
                parts = line.split()
                if len(parts) >= 6:
                    try:
                        residual = parts[-1]
                        efficiency_str = parts[-2].strip('%')
                        speedup = float(parts[-3])
                        iterations = int(parts[-4])
                        time_ms = float(parts[-5])
                        method_name = ' '.join(parts[:-5])
                        
                        omega = 1.0
                        if "ω=" in method_name:
                            omega_match = re.search(r'ω=([0-9.]+)', method_name)
                            if omega_match:
                                omega = float(omega_match.group(1))
                        
                        data['methods'].append(method_name.strip())
                        data['execution_times'].append(time_ms)
                        data['iterations'].append(iterations)
                        data['speedups'].append(speedup)
                        data['efficiencies'].append(float(efficiency_str)/100.0)
                        data['omega_values'].append(omega)
                        data['residuals'].append(residual)
                    except (ValueError, IndexError):
                        continue
            if in_table and ("===" in line or "OPTIMAL" in line):
                break
    
    # Parse strong scaling data (ALL matrix sizes)
    if "Strong Scaling Results" in content:
        lines = content.split('\n')
        in_scaling = False
        for line in lines:
            if "Strong Scaling Results" in line:
                in_scaling = True
                continue
            if in_scaling and "Size" in line and "Threads" in line:
                continue
            if in_scaling and "------" in line:
                continue
            if in_scaling and "Scalability Insights" in line:
                break
            if in_scaling and line.strip():
                parts = line.split()
                if len(parts) >= 6:
                    try:
                        size = int(parts[0])
                        threads = int(parts[1])
                        time_ms = float(parts[2])
                        speedup = float(parts[3])
                        efficiency_str = parts[4].strip('%')
                        iterations = int(parts[5])
                        
                        data['scaling_data'].append({
                            'size': size,
                            'threads': threads,
                            'time': time_ms,
                            'speedup': speedup,
                            'efficiency': float(efficiency_str) / 100.0,
                            'iterations': iterations
                        })
                        
                        # Extract serial baseline
                        if threads == 1:
                            data['serial_data'].append({
                                'size': size,
                                'time': time_ms,
                                'iterations': iterations
                            })
                    except (ValueError, IndexError):
                        continue
    
    # Parse sparse optimization results
    if "Sparse Optimization Results" in content:
        lines = content.split('\n')
        for i, line in enumerate(lines):
            if "Dense Serial:" in line:
                try:
                    data['sparse_data']['dense_serial'] = float(line.split(':')[1].strip().split()[0])
                except:
                    pass
            if "Dense Parallel" in line:
                try:
                    data['sparse_data']['dense_parallel'] = float(line.split(':')[1].strip().split()[0])
                except:
                    pass
            if "Sparse CSR:" in line:
                try:
                    data['sparse_data']['sparse_csr'] = float(line.split(':')[1].strip().split()[0])
                except:
                    pass
    
    return data


def create_comprehensive_plots(data, output_dir='.'):
    """Create comprehensive performance visualizations matching the detailed tables"""
    
    # Set light theme with magma colors
    plt.style.use('seaborn-v0_8-whitegrid')
    magma_colors = ['#fcfdbf', '#fe9f6d', '#de4968', '#8c2981', '#3b0f70', '#000004']
    
    plt.rcParams.update({
        'font.size': 10,
        'axes.titlesize': 14,
        'axes.labelsize': 11,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'legend.fontsize': 9,
        'figure.titlesize': 16,
        'axes.grid': True,
        'grid.alpha': 0.4,
        'grid.color': '#cccccc',
        'axes.facecolor': '#fafafa',
        'figure.facecolor': 'white'
    })
    
    # =========================================================================
    # FIGURE 1: Complete Method Comparison (100x100 matrix)
    # =========================================================================
    if len(data['methods']) > 0:
        fig, axes = plt.subplots(2, 2, figsize=(18, 14))
        fig.suptitle('Complete Performance Analysis: All Methods (100×100 Matrix)', 
                     fontsize=16, fontweight='bold', color='#3b0f70')
        
        methods = data['methods']
        cmap = plt.cm.magma
        colors = [cmap(0.2 + 0.6 * i / len(methods)) for i in range(len(methods))]
        
        # 1a. Execution Time
        ax1 = axes[0, 0]
        bars1 = ax1.barh(methods, data['execution_times'], color=colors, height=0.7)
        ax1.set_xlabel('Execution Time (ms)', fontsize=11)
        ax1.set_title('Execution Time by Method', fontsize=13, fontweight='bold', color='#8c2981')
        ax1.invert_yaxis()
        for i, (bar, val) in enumerate(zip(bars1, data['execution_times'])):
            ax1.text(val + max(data['execution_times']) * 0.02, bar.get_y() + bar.get_height()/2,
                    f'{val:.3f}', va='center', fontsize=8, color='#333333')
        
        # 1b. Speedup
        ax2 = axes[0, 1]
        bars2 = ax2.barh(methods, data['speedups'], color=colors, height=0.7)
        ax2.set_xlabel('Speedup (vs Serial)', fontsize=11)
        ax2.set_title('Speedup by Method', fontsize=13, fontweight='bold', color='#8c2981')
        ax2.axvline(x=1.0, color='#de4968', linestyle='--', linewidth=2, label='Serial baseline')
        ax2.invert_yaxis()
        for i, (bar, val) in enumerate(zip(bars2, data['speedups'])):
            ax2.text(val + max(data['speedups']) * 0.02, bar.get_y() + bar.get_height()/2,
                    f'{val:.2f}×', va='center', fontsize=8, color='#333333')
        
        # 1c. Iterations
        ax3 = axes[1, 0]
        bars3 = ax3.barh(methods, data['iterations'], color=colors, height=0.7)
        ax3.set_xlabel('Iterations to Convergence', fontsize=11)
        ax3.set_title('Convergence Speed by Method', fontsize=13, fontweight='bold', color='#8c2981')
        ax3.invert_yaxis()
        for i, (bar, val) in enumerate(zip(bars3, data['iterations'])):
            ax3.text(val + max(data['iterations']) * 0.02, bar.get_y() + bar.get_height()/2,
                    f'{val}', va='center', fontsize=8, color='#333333')
        
        # 1d. Efficiency
        ax4 = axes[1, 1]
        eff_percent = [e * 100 for e in data['efficiencies']]
        bars4 = ax4.barh(methods, eff_percent, color=colors, height=0.7)
        ax4.set_xlabel('Efficiency (%)', fontsize=11)
        ax4.set_title('Parallel Efficiency by Method', fontsize=13, fontweight='bold', color='#8c2981')
        ax4.axvline(x=100, color='#de4968', linestyle='--', linewidth=2, label='100% efficiency')
        ax4.invert_yaxis()
        for i, (bar, val) in enumerate(zip(bars4, eff_percent)):
            ax4.text(val + max(eff_percent) * 0.02, bar.get_y() + bar.get_height()/2,
                    f'{val:.1f}%', va='center', fontsize=8, color='#333333')
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/jacobi_method_comparison.png', dpi=300, bbox_inches='tight', 
                   facecolor='white')
        plt.close()
        print("   ✅ jacobi_method_comparison.png")
    
    # =========================================================================
    # FIGURE 2: Strong Scaling Analysis (ALL matrix sizes)
    # =========================================================================
    if len(data['scaling_data']) > 0:
        df = pd.DataFrame(data['scaling_data'])
        sizes = sorted(df['size'].unique())
        threads = sorted(df['threads'].unique())
        
        fig, axes = plt.subplots(2, 3, figsize=(20, 14))
        fig.suptitle('Comprehensive Strong Scaling Analysis (100×100 to 20000×20000)', 
                     fontsize=16, fontweight='bold', color='#3b0f70')
        
        # Color mapping for sizes
        size_colors = {size: plt.cm.magma(0.2 + 0.7 * i / len(sizes)) for i, size in enumerate(sizes)}
        
        # 2a. Speedup vs Threads (all sizes)
        ax1 = axes[0, 0]
        for size in sizes:
            subset = df[df['size'] == size]
            ax1.plot(subset['threads'], subset['speedup'], 'o-', 
                    color=size_colors[size], linewidth=2, markersize=6, label=f'{size}×{size}')
        ax1.set_xlabel('Number of Threads', fontsize=11)
        ax1.set_ylabel('Speedup', fontsize=11)
        ax1.set_title('Speedup vs Thread Count', fontsize=13, fontweight='bold', color='#8c2981')
        ax1.legend(loc='upper left', fontsize=7, ncol=2)
        ax1.set_xticks(threads)
        
        # 2b. Efficiency vs Threads (all sizes)
        ax2 = axes[0, 1]
        for size in sizes:
            subset = df[df['size'] == size]
            ax2.plot(subset['threads'], subset['efficiency'] * 100, 's-', 
                    color=size_colors[size], linewidth=2, markersize=6, label=f'{size}×{size}')
        ax2.set_xlabel('Number of Threads', fontsize=11)
        ax2.set_ylabel('Efficiency (%)', fontsize=11)
        ax2.set_title('Efficiency vs Thread Count', fontsize=13, fontweight='bold', color='#8c2981')
        ax2.axhline(y=100, color='#de4968', linestyle='--', linewidth=2, alpha=0.7)
        ax2.legend(loc='upper right', fontsize=7, ncol=2)
        ax2.set_xticks(threads)
        
        # 2c. Execution Time vs Matrix Size (log scale)
        ax3 = axes[0, 2]
        for t in threads:
            subset = df[df['threads'] == t]
            ax3.plot(subset['size'], subset['time'], '^-', 
                    linewidth=2, markersize=6, label=f'{t} threads')
        ax3.set_xlabel('Matrix Size (n)', fontsize=11)
        ax3.set_ylabel('Execution Time (ms)', fontsize=11)
        ax3.set_title('Time vs Matrix Size', fontsize=13, fontweight='bold', color='#8c2981')
        ax3.set_xscale('log')
        ax3.set_yscale('log')
        ax3.legend(loc='upper left', fontsize=8)
        
        # 2d. Speedup Heatmap
        ax4 = axes[1, 0]
        heatmap_data = df.pivot(index='size', columns='threads', values='speedup')
        im = ax4.imshow(heatmap_data.values, cmap='magma', aspect='auto')
        ax4.set_xticks(range(len(threads)))
        ax4.set_xticklabels(threads)
        ax4.set_yticks(range(len(sizes)))
        ax4.set_yticklabels(sizes)
        ax4.set_xlabel('Threads', fontsize=11)
        ax4.set_ylabel('Matrix Size', fontsize=11)
        ax4.set_title('Speedup Heatmap', fontsize=13, fontweight='bold', color='#8c2981')
        cbar = plt.colorbar(im, ax=ax4)
        cbar.set_label('Speedup', fontsize=10)
        # Add text annotations
        for i in range(len(sizes)):
            for j in range(len(threads)):
                val = heatmap_data.values[i, j]
                color = 'black' if val > heatmap_data.values.max() * 0.6 else 'white'
                ax4.text(j, i, f'{val:.1f}', ha='center', va='center', 
                        fontsize=7, color=color, fontweight='bold')
        
        # 2e. Efficiency Heatmap
        ax5 = axes[1, 1]
        eff_heatmap = df.pivot(index='size', columns='threads', values='efficiency') * 100
        im2 = ax5.imshow(eff_heatmap.values, cmap='magma', aspect='auto')
        ax5.set_xticks(range(len(threads)))
        ax5.set_xticklabels(threads)
        ax5.set_yticks(range(len(sizes)))
        ax5.set_yticklabels(sizes)
        ax5.set_xlabel('Threads', fontsize=11)
        ax5.set_ylabel('Matrix Size', fontsize=11)
        ax5.set_title('Efficiency Heatmap (%)', fontsize=13, fontweight='bold', color='#8c2981')
        cbar2 = plt.colorbar(im2, ax=ax5)
        cbar2.set_label('Efficiency (%)', fontsize=10)
        for i in range(len(sizes)):
            for j in range(len(threads)):
                val = eff_heatmap.values[i, j]
                color = 'black' if val > eff_heatmap.values.max() * 0.6 else 'white'
                ax5.text(j, i, f'{val:.0f}', ha='center', va='center', 
                        fontsize=7, color=color, fontweight='bold')
        
        # 2f. Best Configuration Summary
        ax6 = axes[1, 2]
        best_configs = []
        for size in sizes:
            subset = df[df['size'] == size]
            best = subset.loc[subset['speedup'].idxmax()]
            best_configs.append({
                'size': size,
                'best_threads': int(best['threads']),
                'best_speedup': best['speedup'],
                'best_efficiency': best['efficiency'] * 100
            })
        
        best_df = pd.DataFrame(best_configs)
        x_pos = range(len(sizes))
        bars = ax6.bar(x_pos, best_df['best_speedup'], color=[size_colors[s] for s in sizes], width=0.6)
        ax6.set_xticks(x_pos)
        ax6.set_xticklabels([f'{s}' for s in sizes], rotation=45, ha='right', fontsize=8)
        ax6.set_xlabel('Matrix Size', fontsize=11)
        ax6.set_ylabel('Best Speedup Achieved', fontsize=11)
        ax6.set_title('Optimal Speedup per Matrix Size', fontsize=13, fontweight='bold', color='#8c2981')
        for i, (bar, row) in enumerate(zip(bars, best_df.itertuples())):
            ax6.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f'{row.best_threads}T\n{row.best_speedup:.1f}×', 
                    ha='center', va='bottom', fontsize=7, color='#3b0f70')
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/jacobi_strong_scaling.png', dpi=300, bbox_inches='tight',
                   facecolor='white')
        plt.close()
        print("   ✅ jacobi_strong_scaling.png")
    
    # =========================================================================
    # FIGURE 3: Serial Baseline Performance
    # =========================================================================
    if len(data['serial_data']) > 0:
        serial_df = pd.DataFrame(data['serial_data'])
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Serial Baseline Performance: Cache Hierarchy Effects', 
                     fontsize=16, fontweight='bold', color='#3b0f70')
        
        sizes = serial_df['size'].values
        times = serial_df['time'].values
        iterations = serial_df['iterations'].values
        
        # Calculate derived metrics
        elements = sizes ** 2
        memory_mb = elements * 8 / (1024 * 1024)
        time_per_iter = times / iterations
        
        cmap = plt.cm.magma
        colors = [cmap(0.2 + 0.7 * i / len(sizes)) for i in range(len(sizes))]
        
        # 3a. Execution Time vs Matrix Size
        ax1 = axes[0, 0]
        ax1.bar(range(len(sizes)), times, color=colors, width=0.7)
        ax1.set_xticks(range(len(sizes)))
        ax1.set_xticklabels([f'{s}' for s in sizes], rotation=45, ha='right')
        ax1.set_xlabel('Matrix Size (n)', fontsize=11)
        ax1.set_ylabel('Execution Time (ms)', fontsize=11)
        ax1.set_title('Serial Execution Time', fontsize=13, fontweight='bold', color='#8c2981')
        for i, (t, s) in enumerate(zip(times, sizes)):
            if t > 100:
                ax1.text(i, t + max(times) * 0.02, f'{t:.0f}ms', ha='center', fontsize=8, color='#3b0f70')
            else:
                ax1.text(i, t + max(times) * 0.02, f'{t:.1f}ms', ha='center', fontsize=8, color='#3b0f70')
        
        # 3b. Log-scale time with theoretical O(n²) line
        ax2 = axes[0, 1]
        ax2.loglog(sizes, times, 'o-', color='#8c2981', linewidth=2, markersize=8, label='Measured')
        # Theoretical O(n²) scaling
        theoretical = times[0] * (sizes / sizes[0]) ** 2 * (iterations[0] / iterations)
        ax2.loglog(sizes, theoretical, '--', color='#de4968', linewidth=2, label='O(n²) theoretical')
        ax2.set_xlabel('Matrix Size (n)', fontsize=11)
        ax2.set_ylabel('Execution Time (ms)', fontsize=11)
        ax2.set_title('Scaling Behavior (Log-Log)', fontsize=13, fontweight='bold', color='#8c2981')
        ax2.legend(fontsize=10)
        
        # 3c. Memory Usage
        ax3 = axes[1, 0]
        ax3.bar(range(len(sizes)), memory_mb, color=colors, width=0.7)
        ax3.set_xticks(range(len(sizes)))
        ax3.set_xticklabels([f'{s}' for s in sizes], rotation=45, ha='right')
        ax3.set_xlabel('Matrix Size (n)', fontsize=11)
        ax3.set_ylabel('Memory Usage (MB)', fontsize=11)
        ax3.set_title('Matrix Memory Footprint', fontsize=13, fontweight='bold', color='#8c2981')
        # Add cache threshold lines
        ax3.axhline(y=32, color='#de4968', linestyle='--', linewidth=2, label='L3 Cache (~32MB)')
        ax3.axhline(y=512, color='#8c2981', linestyle='--', linewidth=2, label='RAM threshold')
        ax3.legend(fontsize=9)
        for i, m in enumerate(memory_mb):
            if m > 100:
                ax3.text(i, m + max(memory_mb) * 0.02, f'{m:.0f}MB', ha='center', fontsize=8, color='#3b0f70')
        
        # 3d. Time per Iteration (cache effects)
        ax4 = axes[1, 1]
        ax4.bar(range(len(sizes)), time_per_iter, color=colors, width=0.7)
        ax4.set_xticks(range(len(sizes)))
        ax4.set_xticklabels([f'{s}' for s in sizes], rotation=45, ha='right')
        ax4.set_xlabel('Matrix Size (n)', fontsize=11)
        ax4.set_ylabel('Time per Iteration (ms)', fontsize=11)
        ax4.set_title('Per-Iteration Cost (Cache Effects)', fontsize=13, fontweight='bold', color='#8c2981')
        for i, t in enumerate(time_per_iter):
            ax4.text(i, t + max(time_per_iter) * 0.02, f'{t:.1f}', ha='center', fontsize=8, color='#3b0f70')
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/jacobi_serial_baseline.png', dpi=300, bbox_inches='tight',
                   facecolor='white')
        plt.close()
        print("   ✅ jacobi_serial_baseline.png")
    
    # =========================================================================
    # FIGURE 4: Sparse Matrix Optimization
    # =========================================================================
    if data['sparse_data']:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle('Sparse Matrix Optimization: CSR Format Benefits (4000×4000, 90% Sparse)', 
                     fontsize=14, fontweight='bold', color='#3b0f70')
        
        sparse = data['sparse_data']
        methods = ['Dense Serial', 'Dense Parallel\n(4 threads)', 'Sparse CSR']
        times = [sparse.get('dense_serial', 0), sparse.get('dense_parallel', 0), sparse.get('sparse_csr', 0)]
        
        if all(t > 0 for t in times):
            colors = [plt.cm.magma(0.3), plt.cm.magma(0.5), plt.cm.magma(0.8)]
            
            # 4a. Execution Time Comparison
            ax1 = axes[0]
            bars = ax1.bar(methods, times, color=colors, width=0.6)
            ax1.set_ylabel('Execution Time (ms)', fontsize=11)
            ax1.set_title('Execution Time Comparison', fontsize=13, fontweight='bold', color='#8c2981')
            for bar, t in zip(bars, times):
                ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(times) * 0.02,
                        f'{t:.1f}ms', ha='center', fontsize=10, color='#3b0f70', fontweight='bold')
            
            # Highlight best
            best_idx = times.index(min(times))
            bars[best_idx].set_edgecolor('#fcfdbf')
            bars[best_idx].set_linewidth(3)
            
            # 4b. Speedup Comparison
            ax2 = axes[1]
            speedups = [1.0, times[0]/times[1] if times[1] > 0 else 0, times[0]/times[2] if times[2] > 0 else 0]
            bars2 = ax2.bar(methods, speedups, color=colors, width=0.6)
            ax2.set_ylabel('Speedup (vs Dense Serial)', fontsize=11)
            ax2.set_title('Speedup Comparison', fontsize=13, fontweight='bold', color='#8c2981')
            ax2.axhline(y=1.0, color='#de4968', linestyle='--', linewidth=2)
            for bar, s in zip(bars2, speedups):
                ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(speedups) * 0.02,
                        f'{s:.1f}×', ha='center', fontsize=10, color='#3b0f70', fontweight='bold')
            
            bars2[best_idx].set_edgecolor('#fcfdbf')
            bars2[best_idx].set_linewidth(3)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/jacobi_sparse_optimization.png', dpi=300, bbox_inches='tight',
                   facecolor='white')
        plt.close()
        print("   ✅ jacobi_sparse_optimization.png")
    
    # =========================================================================
    # FIGURE 5: Convergence Analysis
    # =========================================================================
    if len(data['methods']) > 0:
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))
        fig.suptitle('Convergence Analysis: Iteration Count and Time Trade-offs', 
                     fontsize=15, fontweight='bold', color='#3b0f70')
        
        methods = data['methods']
        iterations = data['iterations']
        times = data['execution_times']
        omegas = data['omega_values']
        
        # Color by omega value
        def omega_color(omega):
            if omega < 0.6:
                return '#de4968'
            elif omega < 0.9:
                return '#fe9f6d'
            elif omega <= 1.0:
                return '#fcfdbf'
            else:
                return '#8c2981'
        
        colors = [omega_color(o) for o in omegas]
        
        # 5a. Iterations by Method
        ax1 = axes[0]
        bars = ax1.barh(methods, iterations, color=colors, height=0.7)
        ax1.set_xlabel('Iterations to Convergence', fontsize=11)
        ax1.set_title('Convergence Speed', fontsize=13, fontweight='bold', color='#8c2981')
        ax1.invert_yaxis()
        for bar, it in zip(bars, iterations):
            ax1.text(it + 1, bar.get_y() + bar.get_height()/2, f'{it}', 
                    va='center', fontsize=9, color='#333333')
        
        # 5b. Time vs Iterations scatter
        ax2 = axes[1]
        scatter = ax2.scatter(times, iterations, c=omegas, cmap='magma', 
                             s=150, edgecolors='white', linewidth=1.5)
        ax2.set_xlabel('Execution Time (ms)', fontsize=11)
        ax2.set_ylabel('Iterations', fontsize=11)
        ax2.set_title('Time vs Iterations Trade-off', fontsize=13, fontweight='bold', color='#8c2981')
        cbar = plt.colorbar(scatter, ax=ax2)
        cbar.set_label('Omega (ω)', fontsize=10)
        
        # Annotate points
        for i, method in enumerate(methods):
            short_name = method.split()[0][:8]
            ax2.annotate(short_name, (times[i], iterations[i]), 
                        xytext=(5, 5), textcoords='offset points', fontsize=7, color='#aaaaaa')
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/jacobi_convergence_analysis.png', dpi=300, bbox_inches='tight',
                   facecolor='white')
        plt.close()
        print("   ✅ jacobi_convergence_analysis.png")


def main():
    """Main function to run visualization"""
    
    possible_files = [
        'sparse_test_output.txt',
        'jacobi_massive_output.txt',
        'jacobi_research_output.txt',
        'jacobi_large_matrix_output.txt'
    ]
    
    output_file = None
    for f in possible_files:
        if os.path.exists(f):
            output_file = f
            print(f"📁 Found output file: {f}")
            break
    
    if output_file is None:
        print("❌ No output file found.")
        return
    
    try:
        data = parse_comprehensive_output(output_file)
        
        print(f"📊 Parsed data:")
        print(f"   • Methods: {len(data['methods'])}")
        print(f"   • Scaling configurations: {len(data['scaling_data'])}")
        print(f"   • Serial baselines: {len(data['serial_data'])}")
        print(f"   • Sparse data: {'Yes' if data['sparse_data'] else 'No'}")
        
        print("📈 Creating comprehensive visualizations with magma theme...")
        create_comprehensive_plots(data)
        
        print("\n✅ All visualizations complete!")
        print("📁 Generated charts:")
        print("   📊 jacobi_method_comparison.png   - All 11 methods compared")
        print("   📈 jacobi_strong_scaling.png      - 45 configurations (9 sizes × 5 threads)")
        print("   📉 jacobi_serial_baseline.png     - Serial performance & cache effects")
        print("   ⚡ jacobi_sparse_optimization.png - CSR format benefits")
        print("   🔄 jacobi_convergence_analysis.png - Iteration analysis")
        
        # Open charts on macOS
        import platform
        if platform.system() == "Darwin":
            import subprocess
            charts = [
                'jacobi_method_comparison.png',
                'jacobi_strong_scaling.png', 
                'jacobi_serial_baseline.png',
                'jacobi_sparse_optimization.png',
                'jacobi_convergence_analysis.png'
            ]
            existing = [c for c in charts if os.path.exists(c)]
            if existing:
                subprocess.run(['open'] + existing, check=False)
                print("🖼️ Charts opened automatically")
    
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()