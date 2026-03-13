"""
NMR Peak Assignment Editor - Complete Version with Improved Layout
- Info box positioned beside edit boxes
- Full-sized export buttons
- All features working
"""

import nmrglue as ng
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, TextBox
import sys
import re
import os

class ContourDialog:
    """Dialog for adjusting contour parameters"""
    def __init__(self, parent_editor):
        self.parent = parent_editor
        self.fig = plt.figure(figsize=(6, 4))
        self.fig.suptitle('Contour Settings', fontsize=14, fontweight='bold')
        
        # Current values
        self.start_factor = parent_editor.contour_start_factor
        self.contour_factor = parent_editor.contour_factor
        self.num_contours = parent_editor.num_contours
        
        # Create text boxes
        ax_start = plt.axes([0.35, 0.7, 0.5, 0.08])
        self.start_box = TextBox(ax_start, 'Start Level\n(×max):', 
                                 initial=str(self.start_factor))
        
        ax_factor = plt.axes([0.35, 0.55, 0.5, 0.08])
        self.factor_box = TextBox(ax_factor, 'Contour\nFactor:', 
                                  initial=str(self.contour_factor))
        
        ax_num = plt.axes([0.35, 0.4, 0.5, 0.08])
        self.num_box = TextBox(ax_num, 'Number of\nContours:', 
                               initial=str(self.num_contours))
        
        # Help text
        help_text = (
            'Start Level: Fraction of max intensity for first contour\n'
            'Contour Factor: Multiplier between contour levels\n'
            'Number: Total number of contour levels\n\n'
            'Example: Start=0.1, Factor=1.3, Num=15\n'
            'gives contours at 0.1, 0.13, 0.17, 0.22... × max'
        )
        self.fig.text(0.1, 0.15, help_text, fontsize=8, 
                     verticalalignment='top', family='monospace',
                     bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
        
        # Buttons
        ax_apply = plt.axes([0.2, 0.05, 0.25, 0.08])
        self.btn_apply = Button(ax_apply, 'Apply', color='lightgreen')
        self.btn_apply.on_clicked(self.apply_settings)
        
        ax_cancel = plt.axes([0.55, 0.05, 0.25, 0.08])
        self.btn_cancel = Button(ax_cancel, 'Cancel', color='#ffcccc')
        self.btn_cancel.on_clicked(self.cancel)
        
        plt.show()
    
    def apply_settings(self, event):
        """Apply new contour settings"""
        try:
            self.start_factor = float(self.start_box.text)
            self.contour_factor = float(self.factor_box.text)
            self.num_contours = int(self.num_box.text)
            
            # Validate
            if self.start_factor <= 0 or self.start_factor > 1:
                print("Error: Start level must be between 0 and 1")
                return
            if self.contour_factor <= 1:
                print("Error: Contour factor must be > 1")
                return
            if self.num_contours < 1 or self.num_contours > 50:
                print("Error: Number of contours must be between 1 and 50")
                return
            
            # Update parent
            self.parent.contour_start_factor = self.start_factor
            self.parent.contour_factor = self.contour_factor
            self.parent.num_contours = self.num_contours
            
            print(f"✓ Contour settings updated:")
            print(f"  Start: {self.start_factor}× max")
            print(f"  Factor: {self.contour_factor}")
            print(f"  Levels: {self.num_contours}")
            
            # Redraw spectrum
            self.parent.plot_spectrum(preserve_zoom=True)
            
            plt.close(self.fig)
            
        except ValueError as e:
            print(f"Error: Invalid input - {e}")
    
    def cancel(self, event):
        """Cancel without applying"""
        plt.close(self.fig)


class NMRPeakEditor:
    def __init__(self, ft2_file, peaklist_file):
        """Initialize the NMR Peak Editor"""
        self.ft2_file = ft2_file
        self.peaklist_file = peaklist_file
        
        # Default output filenames
        base_name = os.path.splitext(peaklist_file)[0]
        self.output_list_name = f"{base_name}_modified.list"
        self.output_csv_name = f"{base_name}_output.csv"
        
        # Contour parameters
        self.contour_start_factor = 0.1
        self.contour_factor = 1.3
        self.num_contours = 15
        
        # Load NMR data
        print(f"Loading NMR spectrum: {ft2_file}")
        self.dic, self.data = ng.pipe.read(ft2_file)
        
        # Get spectrum parameters
        self.uc_f2 = ng.pipe.make_uc(self.dic, self.data, dim=1)
        self.uc_f1 = ng.pipe.make_uc(self.dic, self.data, dim=0)
        
        # Store original axis limits
        f2_ppm_scale = self.uc_f2.ppm_scale()
        f1_ppm_scale = self.uc_f1.ppm_scale()
        self.original_xlim = (max(f2_ppm_scale), min(f2_ppm_scale))
        self.original_ylim = (max(f1_ppm_scale), min(f1_ppm_scale))
        
        # Load peaklist
        print(f"Loading peaklist: {peaklist_file}")
        self.peaks = self.load_peaklist(peaklist_file)
        
        # Clean assignments and sort
        self.clean_all_assignments()
        self.peaks.sort(key=lambda x: self.natural_sort_key(x['assignment']))
        
        self.current_peak_idx = 0
        self.selected_peaks = set()
        self.dragging_peak = None
        self.dragging_bulk = False
        self.drag_start_pos = None
        self.bulk_drag_offsets = {}
        self.dropdown_page = 0
        self.peaks_per_page = 8
        
        # Interaction modes
        self.mode = 'cursor'
        self.rect_selector = None
        
        # Store button references
        self.dropdown_button_objects = []
        
        self.setup_plot()
        
    def clean_assignment(self, assignment):
        """Extract number from assignment string"""
        if not assignment:
            return ""
        numbers = re.findall(r'\d+', assignment)
        if numbers:
            return numbers[0]
        return assignment
    
    def clean_all_assignments(self):
        """Clean all peak assignments"""
        print("\nCleaning assignments...")
        for peak in self.peaks:
            original = peak['assignment']
            cleaned = self.clean_assignment(original)
            if original != cleaned:
                print(f"  {original} -> {cleaned}")
            peak['assignment'] = cleaned
    
    def natural_sort_key(self, text):
        """Sort key for natural sorting"""
        try:
            return int(text) if text.isdigit() else text.lower()
        except:
            return text.lower()
    
    def load_peaklist(self, filename):
        """Load peaklist"""
        peaks = []
        
        with open(filename, 'r') as f:
            lines = f.readlines()
        
        header_found = False
        separator_found = False
        
        for i, line in enumerate(lines):
            line_stripped = line.strip()
            
            if not line_stripped:
                continue
            
            if 'Assignment' in line_stripped and ('w1' in line_stripped or 'F1' in line_stripped):
                header_found = True
                continue
            
            if re.match(r'^-+$', line_stripped):
                separator_found = True
                continue
            
            if header_found and not separator_found:
                continue
            
            parts = line_stripped.split()
            
            if len(parts) >= 3:
                try:
                    assignment = parts[0]
                    f1_ppm = float(parts[1])
                    f2_ppm = float(parts[2])
                    
                    height = None
                    if len(parts) > 3:
                        try:
                            height_str = parts[3]
                            if height_str.upper() not in ['N/A', 'NA', 'NULL', '']:
                                height = float(height_str)
                        except (ValueError, IndexError):
                            pass
                    
                    volume = None
                    if len(parts) > 4:
                        try:
                            volume_str = parts[4]
                            if volume_str.upper() not in ['N/A', 'NA', 'NULL', '']:
                                volume = float(volume_str)
                        except (ValueError, IndexError):
                            pass
                    
                    peak = {
                        'assignment': assignment,
                        'f1_ppm': f1_ppm,
                        'f2_ppm': f2_ppm,
                        'height': height,
                        'volume': volume
                    }
                    peaks.append(peak)
                    
                except (ValueError, IndexError) as e:
                    print(f"Warning: Could not parse line {i+1}: {line_stripped}")
                    continue
        
        print(f"Loaded {len(peaks)} peaks")
        return peaks
        
    def get_peak_height(self, f1_ppm, f2_ppm, region_size=5):
        """Extract peak height"""
        try:
            f1_pt = self.uc_f1(f1_ppm, "ppm")
            f2_pt = self.uc_f2(f2_ppm, "ppm")
            
            f1_start = max(0, int(f1_pt) - region_size)
            f1_end = min(self.data.shape[0], int(f1_pt) + region_size + 1)
            f2_start = max(0, int(f2_pt) - region_size)
            f2_end = min(self.data.shape[1], int(f2_pt) + region_size + 1)
            
            if f1_start >= f1_end or f2_start >= f2_end:
                return 0.0
            
            region = self.data[f1_start:f1_end, f2_start:f2_end]
            
            if region.size == 0:
                return 0.0
            
            height = np.max(region)
            return height
            
        except Exception as e:
            print(f"Error getting height: {e}")
            return 0.0
    
    def update_peak_heights(self):
        """Update all peak heights"""
        print("\nUpdating peak heights...")
        successful = 0
        failed = 0
        
        for i, peak in enumerate(self.peaks):
            try:
                height = self.get_peak_height(peak['f1_ppm'], peak['f2_ppm'])
                if height > 0:
                    peak['height'] = height
                    successful += 1
                    print(f"Peak {i+1}/{len(self.peaks)}: {peak['assignment']} - Height: {height}")
                else:
                    failed += 1
            except Exception as e:
                print(f"Peak {i+1}: Error - {e}")
                failed += 1
        
        print(f"\nCompleted: {successful} successful, {failed} failed")
    
    def open_contour_settings(self, event):
        """Open contour settings"""
        ContourDialog(self)
    
    def setup_plot(self):
        """Setup the plot"""
        self.fig = plt.figure(figsize=(16, 9))
        
        # Main spectrum
        self.ax = plt.subplot2grid((5, 5), (0, 0), colspan=4, rowspan=5)
        
        # Control panel
        self.ax_controls = plt.subplot2grid((5, 5), (0, 4), rowspan=5)
        self.ax_controls.axis('off')
        
        self.plot_spectrum()
        self.setup_controls()
        
        # Mouse events
        self.cid_press = self.fig.canvas.mpl_connect('button_press_event', self.on_mouse_press)
        self.cid_release = self.fig.canvas.mpl_connect('button_release_event', self.on_mouse_release)
        self.cid_move = self.fig.canvas.mpl_connect('motion_notify_event', self.on_mouse_move)
        
        plt.tight_layout()
        
    def plot_spectrum(self, preserve_zoom=False):
        """Plot spectrum"""
        if preserve_zoom:
            xlim = self.ax.get_xlim()
            ylim = self.ax.get_ylim()
        
        self.ax.clear()
        
        f2_ppm_scale = self.uc_f2.ppm_scale()
        f1_ppm_scale = self.uc_f1.ppm_scale()
        
        contour_start = np.max(self.data) * self.contour_start_factor
        levels = contour_start * self.contour_factor ** np.arange(self.num_contours)
        
        self.ax.contour(f2_ppm_scale, f1_ppm_scale, self.data, 
                       levels=levels, colors='black', linewidths=0.5)
        
        for i, peak in enumerate(self.peaks):
            if i in self.selected_peaks:
                color, marker, size, alpha = 'green', 'o', 120, 0.8
            elif i == self.current_peak_idx:
                color, marker, size, alpha = 'red', 'o', 150, 0.7
            else:
                color, marker, size, alpha = 'blue', 'x', 60, 0.7
            
            self.ax.scatter(peak['f2_ppm'], peak['f1_ppm'], 
                          c=color, marker=marker, s=size, alpha=alpha, 
                          edgecolors='black', linewidths=1.5)
            
            if i == self.current_peak_idx:
                self.ax.annotate(peak['assignment'], 
                               (peak['f2_ppm'], peak['f1_ppm']),
                               xytext=(15, 15), textcoords='offset points',
                               bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.8),
                               fontsize=11, fontweight='bold',
                               arrowprops=dict(arrowstyle='->', color='red', lw=1.5))
            elif i in self.selected_peaks:
                self.ax.annotate(peak['assignment'], 
                               (peak['f2_ppm'], peak['f1_ppm']),
                               xytext=(8, 8), textcoords='offset points',
                               fontsize=9, color='green', fontweight='bold')
            else:
                self.ax.annotate(peak['assignment'], 
                               (peak['f2_ppm'], peak['f1_ppm']),
                               xytext=(5, 5), textcoords='offset points',
                               fontsize=8, alpha=0.6)
        
        if preserve_zoom:
            self.ax.set_xlim(xlim)
            self.ax.set_ylim(ylim)
        else:
            self.ax.set_xlim(self.original_xlim)
            self.ax.set_ylim(self.original_ylim)
        
        self.ax.set_xlabel('F2 (ppm)', fontsize=13)
        self.ax.set_ylabel('F1 (ppm)', fontsize=13)
        
        mode_text = {
            'cursor': 'CURSOR MODE: Click to select | Drag to move',
            'zoom': 'ZOOM MODE: Drag to zoom | Right-click to reset',
            'select': 'SELECT MODE: Drag area to select multiple peaks'
        }
        title = f'NMR Spectrum | {mode_text.get(self.mode, "")} | Selected: {len(self.selected_peaks)}'
        self.ax.set_title(title, fontsize=13, fontweight='bold', pad=15)
        
        self.fig.canvas.draw_idle()
    
    def setup_controls(self):
        """Setup controls with NEW LAYOUT"""
        
        # Mode buttons at top
        ax_cursor = plt.axes([0.82, 0.955, 0.05, 0.03])
        ax_zoom = plt.axes([0.88, 0.955, 0.05, 0.03])
        ax_select = plt.axes([0.94, 0.955, 0.05, 0.03])
        
        self.btn_cursor = Button(ax_cursor, 'Cursor', color='lightgreen')
        self.btn_zoom = Button(ax_zoom, 'Zoom', color='lightgray')
        self.btn_select = Button(ax_select, 'Select', color='lightgray')
        
        self.btn_cursor.on_clicked(self.set_cursor_mode)
        self.btn_zoom.on_clicked(self.set_zoom_mode)
        self.btn_select.on_clicked(self.set_select_mode)
        
        # View controls
        ax_reset = plt.axes([0.82, 0.915, 0.08, 0.03])
        ax_clear = plt.axes([0.91, 0.915, 0.08, 0.03])
        self.btn_reset_zoom = Button(ax_reset, 'Reset View')
        self.btn_clear_sel = Button(ax_clear, 'Clear Sel')
        self.btn_reset_zoom.on_clicked(self.reset_zoom)
        self.btn_clear_sel.on_clicked(self.clear_selection)
        
        # LEFT COLUMN: Text boxes
        current = self.peaks[self.current_peak_idx] if self.peaks else {'assignment': ''}
        
        ax_textbox = plt.axes([0.82, 0.84, 0.08, 0.04])
        self.textbox = TextBox(ax_textbox, 'Edit:', initial=current['assignment'])
        self.textbox.on_submit(self.update_assignment)
        self.textbox.label.set_fontsize(8)
        
        ax_f1box = plt.axes([0.82, 0.78, 0.08, 0.04])
        f1_initial = f"{current['f1_ppm']:.3f}" if self.peaks else "0.000"
        self.f1_textbox = TextBox(ax_f1box, 'F1:', initial=f1_initial)
        self.f1_textbox.on_submit(self.update_f1)
        self.f1_textbox.label.set_fontsize(8)
        
        ax_f2box = plt.axes([0.82, 0.72, 0.08, 0.04])
        f2_initial = f"{current['f2_ppm']:.3f}" if self.peaks else "0.000"
        self.f2_textbox = TextBox(ax_f2box, 'F2:', initial=f2_initial)
        self.f2_textbox.on_submit(self.update_f2)
        self.f2_textbox.label.set_fontsize(8)
        
        # RIGHT COLUMN: Info box (beside text boxes)
        ax_info = plt.axes([0.91, 0.72, 0.08, 0.16])
        ax_info.axis('off')
        self.ax_info = ax_info
        self.update_info_display()
        
        # Dropdown navigation
        ax_dropdown_prev = plt.axes([0.82, 0.66, 0.07, 0.04])
        ax_dropdown_next = plt.axes([0.91, 0.66, 0.07, 0.04])
        self.btn_dropdown_prev = Button(ax_dropdown_prev, '◄')
        self.btn_dropdown_next = Button(ax_dropdown_next, '►')
        self.btn_dropdown_prev.on_clicked(self.dropdown_prev_page)
        self.btn_dropdown_next.on_clicked(self.dropdown_next_page)
        
        # Dropdown display
        self.dropdown_buttons = []
        self.update_dropdown()
        
        # Navigation buttons
        ax_prev = plt.axes([0.82, 0.36, 0.07, 0.04])
        ax_next = plt.axes([0.91, 0.36, 0.07, 0.04])
        self.btn_prev = Button(ax_prev, 'Prev')
        self.btn_next = Button(ax_next, 'Next')
        self.btn_prev.on_clicked(self.prev_peak)
        self.btn_next.on_clicked(self.next_peak)
        
        # Delete button
        ax_delete = plt.axes([0.82, 0.30, 0.16, 0.04])
        self.btn_delete = Button(ax_delete, 'Delete Peak', color='#ffcccc')
        self.btn_delete.on_clicked(self.delete_peak)
        
        # Update heights button
        ax_update = plt.axes([0.82, 0.24, 0.16, 0.04])
        self.btn_update = Button(ax_update, 'Update Heights')
        self.btn_update.on_clicked(self.on_update_heights)
        
        # Contour settings button
        ax_contour = plt.axes([0.82, 0.18, 0.16, 0.04])
        self.btn_contour = Button(ax_contour, 'Contour Settings', color='#e6f3ff')
        self.btn_contour.on_clicked(self.open_contour_settings)
        
        # Export filename text boxes - NORMAL SIZE
        ax_list_filename = plt.axes([0.82, 0.11, 0.16, 0.03])
        self.list_filename_box = TextBox(ax_list_filename, 'List:', initial=self.output_list_name)
        self.list_filename_box.label.set_fontsize(8)
        
        ax_csv_filename = plt.axes([0.82, 0.06, 0.16, 0.03])
        self.csv_filename_box = TextBox(ax_csv_filename, 'CSV:', initial=self.output_csv_name)
        self.csv_filename_box.label.set_fontsize(8)
        
        # Export buttons - NORMAL SIZE
        ax_export_list = plt.axes([0.82, 0.02, 0.16, 0.03])
        self.btn_export_list = Button(ax_export_list, 'Export Sparky List', color='#ccffcc')
        self.btn_export_list.on_clicked(self.export_sparky_list)
        
        ax_export_csv = plt.axes([0.82, -0.01, 0.16, 0.03])
        self.btn_export_csv = Button(ax_export_csv, 'Export CSV', color='#ccffcc')
        self.btn_export_csv.on_clicked(self.export_csv)
    
    def set_cursor_mode(self, event):
        self.mode = 'cursor'
        self.btn_cursor.color = 'lightgreen'
        self.btn_zoom.color = 'lightgray'
        self.btn_select.color = 'lightgray'
        self.update_title()
    
    def set_zoom_mode(self, event):
        self.mode = 'zoom'
        self.btn_cursor.color = 'lightgray'
        self.btn_zoom.color = 'lightgreen'
        self.btn_select.color = 'lightgray'
        self.update_title()
    
    def set_select_mode(self, event):
        self.mode = 'select'
        self.btn_cursor.color = 'lightgray'
        self.btn_zoom.color = 'lightgray'
        self.btn_select.color = 'lightgreen'
        self.update_title()
    
    def update_title(self):
        mode_text = {
            'cursor': 'CURSOR MODE: Click to select | Drag to move',
            'zoom': 'ZOOM MODE: Drag to zoom | Right-click to reset',
            'select': 'SELECT MODE: Drag area to select multiple peaks'
        }
        title = f'NMR Spectrum | {mode_text.get(self.mode, "")} | Selected: {len(self.selected_peaks)}'
        self.ax.set_title(title, fontsize=13, fontweight='bold', pad=15)
        self.fig.canvas.draw_idle()
    
    def reset_zoom(self, event):
        self.ax.set_xlim(self.original_xlim)
        self.ax.set_ylim(self.original_ylim)
        self.fig.canvas.draw_idle()
    
    def clear_selection(self, event):
        self.selected_peaks.clear()
        self.plot_spectrum(preserve_zoom=True)
    
    def update_info_display(self):
        """Update info display - smaller, compact version"""
        self.ax_info.clear()
        self.ax_info.axis('off')
        
        if not self.peaks:
            info_text = "No peaks"
        else:
            current = self.peaks[self.current_peak_idx]
            height_str = f"{current['height']:.1e}" if current['height'] else "N/A"
            info_text = (f"#{self.current_peak_idx + 1}\n"
                        f"{current['assignment']}\n"
                        f"F1:{current['f1_ppm']:.2f}\n"
                        f"F2:{current['f2_ppm']:.2f}\n"
                        f"H:{height_str}\n"
                        f"Sel:{len(self.selected_peaks)}")
        
        self.ax_info.text(0.5, 0.5, info_text, 
                         fontsize=7.5, 
                         verticalalignment='center',
                         horizontalalignment='center',
                         fontfamily='monospace',
                         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7),
                         transform=self.ax_info.transAxes)
    
    def update_dropdown(self):
        for btn_ax in self.dropdown_buttons:
            btn_ax.remove()
        self.dropdown_buttons = []
        self.dropdown_button_objects = []
        
        if not self.peaks:
            return
        
        start_idx = self.dropdown_page * self.peaks_per_page
        end_idx = min(len(self.peaks), start_idx + self.peaks_per_page)
        
        for i, idx in enumerate(range(start_idx, end_idx)):
            peak = self.peaks[idx]
            y_pos = 0.63 - i * 0.033
            ax_item = plt.axes([0.82, y_pos, 0.16, 0.031])
            
            label = f"{peak['assignment']}"
            if idx in self.selected_peaks:
                color = 'lightgreen'
            elif idx == self.current_peak_idx:
                color = 'lightcoral'
            else:
                color = 'lightgray'
            
            btn = Button(ax_item, label, color=color, hovercolor='yellow')
            btn.on_clicked(lambda event, peak_idx=idx: self.select_peak_by_idx(peak_idx))
            
            self.dropdown_buttons.append(ax_item)
            self.dropdown_button_objects.append(btn)
        
        self.fig.canvas.draw_idle()
    
    def select_peak_by_idx(self, peak_idx):
        self.current_peak_idx = peak_idx
        self.textbox.set_val(self.peaks[self.current_peak_idx]['assignment'])
        self.f1_textbox.set_val(f"{self.peaks[self.current_peak_idx]['f1_ppm']:.3f}")
        self.f2_textbox.set_val(f"{self.peaks[self.current_peak_idx]['f2_ppm']:.3f}")
        self.update_display()
    
    def dropdown_prev_page(self, event):
        if self.dropdown_page > 0:
            self.dropdown_page -= 1
            self.update_dropdown()
    
    def dropdown_next_page(self, event):
        max_page = (len(self.peaks) - 1) // self.peaks_per_page
        if self.dropdown_page < max_page:
            self.dropdown_page += 1
            self.update_dropdown()
    
    def on_mouse_press(self, event):
        if event.inaxes != self.ax:
            return
        
        x, y = event.xdata, event.ydata
        if x is None or y is None:
            return
        
        if self.mode == 'cursor':
            if event.dblclick:
                self.add_peak(x, y)
                return
            
            min_dist = float('inf')
            nearest_idx = None
            
            for i, peak in enumerate(self.peaks):
                dist = np.sqrt((peak['f2_ppm'] - x)**2 + (peak['f1_ppm'] - y)**2)
                if dist < min_dist:
                    min_dist = dist
                    nearest_idx = i
            
            if min_dist < 0.5:
                if nearest_idx in self.selected_peaks:
                    self.dragging_bulk = True
                    self.drag_start_pos = (x, y)
                    self.bulk_drag_offsets = {}
                    for idx in self.selected_peaks:
                        peak = self.peaks[idx]
                        self.bulk_drag_offsets[idx] = (
                            peak['f2_ppm'] - x,
                            peak['f1_ppm'] - y
                        )
                else:
                    self.current_peak_idx = nearest_idx
                    self.dragging_peak = nearest_idx
                    self.textbox.set_val(self.peaks[self.current_peak_idx]['assignment'])
                    self.f1_textbox.set_val(f"{self.peaks[self.current_peak_idx]['f1_ppm']:.3f}")
                    self.f2_textbox.set_val(f"{self.peaks[self.current_peak_idx]['f2_ppm']:.3f}")
                    self.update_display()
        
        elif self.mode == 'zoom':
            if event.button == 3:
                self.reset_zoom(None)
            else:
                self.drag_start_pos = (x, y)
        
        elif self.mode == 'select':
            self.drag_start_pos = (x, y)
    
    def on_mouse_release(self, event):
        if event.inaxes != self.ax:
            self.dragging_peak = None
            self.dragging_bulk = False
            self.drag_start_pos = None
            return
        
        x, y = event.xdata, event.ydata
        if x is None or y is None:
            self.dragging_peak = None
            self.dragging_bulk = False
            self.drag_start_pos = None
            return
        
        if self.mode == 'zoom' and self.drag_start_pos:
            x0, y0 = self.drag_start_pos
            if abs(x - x0) > 0.1 and abs(y - y0) > 0.1:
                xlim = (max(x0, x), min(x0, x))
                ylim = (max(y0, y), min(y0, y))
                self.ax.set_xlim(xlim)
                self.ax.set_ylim(ylim)
                self.fig.canvas.draw_idle()
        
        elif self.mode == 'select' and self.drag_start_pos:
            x0, y0 = self.drag_start_pos
            x_min, x_max = sorted([x0, x])
            y_min, y_max = sorted([y0, y])
            
            for i, peak in enumerate(self.peaks):
                if (x_min <= peak['f2_ppm'] <= x_max and 
                    y_min <= peak['f1_ppm'] <= y_max):
                    self.selected_peaks.add(i)
            
            self.plot_spectrum(preserve_zoom=True)
            self.update_dropdown()
        
        self.dragging_peak = None
        self.dragging_bulk = False
        self.drag_start_pos = None
        self.bulk_drag_offsets = {}
    
    def on_mouse_move(self, event):
        if event.inaxes != self.ax:
            return
        
        x, y = event.xdata, event.ydata
        if x is None or y is None:
            return
        
        if self.mode == 'cursor':
            if self.dragging_bulk:
                for idx in self.selected_peaks:
                    offset_x, offset_y = self.bulk_drag_offsets[idx]
                    self.peaks[idx]['f2_ppm'] = x + offset_x
                    self.peaks[idx]['f1_ppm'] = y + offset_y
                
                if self.current_peak_idx in self.selected_peaks:
                    self.f1_textbox.set_val(f"{self.peaks[self.current_peak_idx]['f1_ppm']:.3f}")
                    self.f2_textbox.set_val(f"{self.peaks[self.current_peak_idx]['f2_ppm']:.3f}")
                
                self.plot_spectrum(preserve_zoom=True)
                self.update_info_display()
            
            elif self.dragging_peak is not None:
                self.peaks[self.dragging_peak]['f1_ppm'] = y
                self.peaks[self.dragging_peak]['f2_ppm'] = x
                self.f1_textbox.set_val(f"{y:.3f}")
                self.f2_textbox.set_val(f"{x:.3f}")
                self.plot_spectrum(preserve_zoom=True)
                self.update_info_display()
    
    def add_peak(self, f2_ppm, f1_ppm):
        existing_numbers = []
        for peak in self.peaks:
            try:
                num = int(peak['assignment'])
                existing_numbers.append(num)
            except:
                pass
        
        new_num = max(existing_numbers) + 1 if existing_numbers else 1
        
        new_peak = {
            'assignment': str(new_num),
            'f1_ppm': f1_ppm,
            'f2_ppm': f2_ppm,
            'height': self.get_peak_height(f1_ppm, f2_ppm),
            'volume': None
        }
        
        self.peaks.append(new_peak)
        self.peaks.sort(key=lambda x: self.natural_sort_key(x['assignment']))
        
        for i, peak in enumerate(self.peaks):
            if peak['assignment'] == str(new_num):
                self.current_peak_idx = i
                break
        
        self.textbox.set_val(self.peaks[self.current_peak_idx]['assignment'])
        self.f1_textbox.set_val(f"{f1_ppm:.3f}")
        self.f2_textbox.set_val(f"{f2_ppm:.3f}")
        
        self.update_display()
    
    def delete_peak(self, event):
        if not self.peaks:
            return
        
        if self.current_peak_idx in self.selected_peaks:
            self.selected_peaks.remove(self.current_peak_idx)
        
        new_selected = set()
        for idx in self.selected_peaks:
            if idx > self.current_peak_idx:
                new_selected.add(idx - 1)
            else:
                new_selected.add(idx)
        self.selected_peaks = new_selected
        
        del self.peaks[self.current_peak_idx]
        
        if self.peaks:
            self.current_peak_idx = min(self.current_peak_idx, len(self.peaks) - 1)
            self.textbox.set_val(self.peaks[self.current_peak_idx]['assignment'])
            self.f1_textbox.set_val(f"{self.peaks[self.current_peak_idx]['f1_ppm']:.3f}")
            self.f2_textbox.set_val(f"{self.peaks[self.current_peak_idx]['f2_ppm']:.3f}")
        
        self.update_display()
    
    def update_display(self):
        self.update_info_display()
        self.update_dropdown()
        self.plot_spectrum(preserve_zoom=True)
    
    def update_assignment(self, text):
        if not self.peaks:
            return
        
        self.peaks[self.current_peak_idx]['assignment'] = text
        self.peaks.sort(key=lambda x: self.natural_sort_key(x['assignment']))
        
        for i, peak in enumerate(self.peaks):
            if peak['assignment'] == text:
                self.current_peak_idx = i
                break
        
        self.update_display()
    
    def update_f1(self, text):
        if not self.peaks:
            return
        try:
            f1 = float(text)
            self.peaks[self.current_peak_idx]['f1_ppm'] = f1
            self.update_display()
        except ValueError:
            pass
    
    def update_f2(self, text):
        if not self.peaks:
            return
        try:
            f2 = float(text)
            self.peaks[self.current_peak_idx]['f2_ppm'] = f2
            self.update_display()
        except ValueError:
            pass
    
    def prev_peak(self, event):
        if not self.peaks:
            return
        self.current_peak_idx = (self.current_peak_idx - 1) % len(self.peaks)
        self.textbox.set_val(self.peaks[self.current_peak_idx]['assignment'])
        self.f1_textbox.set_val(f"{self.peaks[self.current_peak_idx]['f1_ppm']:.3f}")
        self.f2_textbox.set_val(f"{self.peaks[self.current_peak_idx]['f2_ppm']:.3f}")
        self.update_display()
    
    def next_peak(self, event):
        if not self.peaks:
            return
        self.current_peak_idx = (self.current_peak_idx + 1) % len(self.peaks)
        self.textbox.set_val(self.peaks[self.current_peak_idx]['assignment'])
        self.f1_textbox.set_val(f"{self.peaks[self.current_peak_idx]['f1_ppm']:.3f}")
        self.f2_textbox.set_val(f"{self.peaks[self.current_peak_idx]['f2_ppm']:.3f}")
        self.update_display()
    
    def on_update_heights(self, event):
        self.update_peak_heights()
        self.update_display()
    
    def export_sparky_list(self, event):
        output_file = self.list_filename_box.text
        if not output_file.endswith('.list'):
            output_file += '.list'
        
        try:
            with open(output_file, 'w') as f:
                f.write(f"{'Assignment':<15} {'w1':>10} {'w2':>10} {'Height':>12} {'Volume':>12}\n")
                f.write("-" * 70 + "\n")
                
                for peak in self.peaks:
                    height_str = f"{peak['height']:.6e}" if peak['height'] else "N/A"
                    volume_str = f"{peak['volume']:.6e}" if peak['volume'] else "N/A"
                    f.write(f"{peak['assignment']:<15} {peak['f1_ppm']:>10.3f} {peak['f2_ppm']:>10.3f} "
                           f"{height_str:>12} {volume_str:>12}\n")
            
            print(f"✓ Exported: {output_file}")
        except Exception as e:
            print(f"✗ Error: {e}")
    
    def export_csv(self, event):
        output_file = self.csv_filename_box.text
        if not output_file.endswith('.csv'):
            output_file += '.csv'
        
        try:
            with open(output_file, 'w') as f:
                f.write("Assignment,F1_ppm,F2_ppm,Height,Volume\n")
                for peak in self.peaks:
                    height_str = f"{peak['height']:.6e}" if peak['height'] else ""
                    volume_str = f"{peak['volume']:.6e}" if peak['volume'] else ""
                    f.write(f"{peak['assignment']},{peak['f1_ppm']},{peak['f2_ppm']},"
                           f"{height_str},{volume_str}\n")
            
            print(f"✓ Exported: {output_file}")
        except Exception as e:
            print(f"✗ Error: {e}")
    
    def run(self):
        print("\n" + "="*70)
        print("NMR Peak Assignment Editor")
        print("="*70)
        plt.show()


def main():
    if len(sys.argv) < 3:
        print("Usage: python nmr_peak_editor.py <ft2_file> <peaklist_file>")
        sys.exit(1)
    
    ft2_file = sys.argv[1]
    peaklist_file = sys.argv[2]
    
    editor = NMRPeakEditor(ft2_file, peaklist_file)
    editor.run()


if __name__ == "__main__":
    main()
