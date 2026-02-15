def main():
    #!/usr/bin/env -S uv run --script
    # -*- python -*-
    #
    # /// script
    # requires-python = ">=3.12"
    # dependencies = [
    #     "matplotlib",
    #     "numpy",
    #     "soundfile",
    #     "mutagen",
    #     "click",
    #     "scipy",
    # ]
    # ///
    
    import click
    from pathlib import Path
    import numpy as np
    import soundfile
    import matplotlib.pyplot as plt
    import sys
    from mutagen import File as MutagenFile
    from scipy.signal import find_peaks, peak_widths
    
    def calculate_bpm_spectrum(data, samplerate):
        """
        Calculates the BPM spectrum (mono_amp) and frequency resolution (freqres).
        
        This implementation uses the full sample rate to maximize frequency resolution 
        for the envelope analysis and subsequent FFT.
        """
        
        # 1. Convert to mono if necessary and take absolute value (envelope approximation)
        if data.ndim > 1:
            mono_data = np.mean(data, axis=1)
        else:
            mono_data = data
            
        # 2. Use the full signal for envelope analysis (no downsampling)
        envelope = np.abs(mono_data) # Using absolute value as a simple envelope
        envelope_samplerate = samplerate
        
        # 3. Apply FFT to find periodicities (BPM)
        N = len(envelope)
        
        fft_result = np.fft.fft(envelope)
        
        # Take magnitude spectrum of the first half ( positive frequencies)
        magnitude_spectrum = np.abs(fft_result[:N // 2])
        
        # Calculate frequency resolution (Hz per index)
        hz_res = envelope_samplerate / N
        
        # Convert frequency resolution to BPM per index (BPM = Hz * 60)
        # freqres is BPM / index
        freqres = hz_res * 60
        
        # mono_amp is the magnitude spectrum
        mono_amp = magnitude_spectrum
        
        return mono_amp, freqres
    
    def calculate_ticks(start_bpm, end_bpm, freqres):
        """
        Calculates x-axis ticks (indices) and labels (BPM values) 
        that are factors of 10 BPM within the specified range.
        """
        
        # Determine the first factor of 10 BPM >= start_bpm
        first_tick_bpm = np.ceil(start_bpm / 10.0) * 10.0
        
        tick_l = []
        tick_x = []
        
        current_bpm = first_tick_bpm
        
        while current_bpm <= end_bpm:
            if current_bpm >= start_bpm:
                # Calculate index: Index = BPM / freqres
                index = int(current_bpm / freqres)
                
                tick_l.append(int(current_bpm))
                tick_x.append(index)
                
            current_bpm += 10.0
            
        return tick_x, tick_l
    
    @click.group()
    def cli():
        """A tool for plotting BPM analysis results."""
        pass
    
    @cli.command()
    @click.argument('audio_file', type=click.Path(exists=True, path_type=Path))
    @click.option('-s', '--start', 'start_bpm', type=float, default=120.0, help='Start frequency (BPM).')
    @click.option('-b', '--band', 'band_bpm', type=float, default=10.0, help='Frequency band size (BPM).')
    @click.option('-o', '--output', 'output_path', type=click.Path(path_type=Path), default="dp-hbfs.pdf", help='Output path for the graphics file.')
    def bpm(audio_file: Path, start_bpm: float, band_bpm: float, output_path: Path):
        """
        Analyze and plot BPM spectrum for an AUDIO_FILE.
        """
        
        click.echo(f"Loading file: {audio_file}")
        
        # --- 1. Load Audio Data ---
        try:
            data, samplerate = soundfile.read(audio_file)
        except Exception as e:
            click.echo(f"Error reading audio file: {e}", err=True)
            sys.exit(1)
    
        click.echo("Calculating spectrum")
    
        # --- 2. Calculate BPM Spectrum and Resolution ---
        mono_amp, freqres = calculate_bpm_spectrum(data, samplerate)
        # print(f'{mono_amp.shape=} {freqres=} {samplerate=}')
        
        if freqres == 0:
            click.echo("Error: Frequency resolution (freqres) is zero.", err=True)
            sys.exit(1)
    
        click.echo("Making plot")
    
        # --- 3. Determine Plot Title using Mutagen ---
        plot_title = audio_file.stem # Default title
        try:
            tags = MutagenFile(audio_file)
            
            # Helper function to extract tag value
            def get_tag_value(tags, keys):
                for key in keys:
                    value = tags.get(key)
                    if value:
                        # Handle common tag types (ID3, FLAC, etc.)
                        if isinstance(value, list) and value:
                            return str(value[0])
                        elif hasattr(value, 'text') and value.text:
                            return str(value.text[0])
                        elif isinstance(value, str):
                            return value
                return None
    
            title = get_tag_value(tags, ['TIT2', 'title'])
            album = get_tag_value(tags, ['TALB', 'album'])
            
            if title and album:
                plot_title = f"{title} ({album})"
            elif title:
                plot_title = title
            elif album:
                plot_title = album
                
        except Exception as e:
            click.echo(f"Warning: Could not read metadata tags using mutagen: {e}", err=True)
            # Fallback to stem name
            
        # --- 4. Calculate Bounds and Ticks ---
        
        end_bpm = start_bpm + band_bpm
        
        # Calculate indices based on BPM and freqres (Index = BPM / freqres)
        lo = int(start_bpm / freqres)
        hi = int(end_bpm / freqres)
        
        # Ensure bounds are valid for the calculated spectrum array
        if lo < 0: lo = 0
        if hi > len(mono_amp): hi = len(mono_amp)
        
        if lo >= hi:
            click.echo(f"Calculated bounds are invalid: lo={lo}, hi={hi}. Check start/band parameters or spectrum calculation.", err=True)
            sys.exit(1)
    
        # Calculate ticks and labels
        tick_x, tick_l = calculate_ticks(start_bpm, end_bpm, freqres)
    
        # --- 5. Plotting Logic ---
        dat = mono_amp[lo:hi]
        # print(f'{dat.shape=} {lo=} {hi=}')
        
        plt.clf()
        
        # Create the x-axis values corresponding to the data slice (dat)
        x_indices = np.arange(lo, hi)
        x_bpm = x_indices * freqres
        
        plt.plot(x_bpm, dat, linewidth=0.1, color='black', drawstyle='steps-pre') # Use steps-pre for FFT data visualization
        plt.title(plot_title)
        
        # --- 6. Find and Annotate Top 3 Peaks ---
        
        # Find peaks in the plotted data (dat). 
        # We use a minimum distance (e.g., 1 BPM separation) to ensure distinct peaks.
        # Distance in indices = 1 BPM / freqres
        min_peak_distance_indices = int(1.0 / freqres)
        if min_peak_distance_indices < 1:
            min_peak_distance_indices = 1
            
        # indices_relative are indices within the 'dat' array (0 to len(dat)-1)
        indices_relative, properties = find_peaks(dat, distance=min_peak_distance_indices)
        
        if len(indices_relative) == 0:
            click.echo("Warning: No significant peaks found in the specified BPM range.", err=True)
            top_peaks_data = []
        else:
            # Calculate peak widths at half height (rel_height=0.5)
            # widths, width_heights, left_ips, right_ips
            widths_data = peak_widths(dat, indices_relative, rel_height=0.5)
            widths_indices = widths_data[0]
            
            # Combine magnitude, relative index, and width
            peak_magnitudes = dat[indices_relative]
            
            # Sort peaks by magnitude (descending)
            sorted_indices = np.argsort(peak_magnitudes)[::-1]
            
            # Select top 3 peaks and their corresponding widths
            top_indices = sorted_indices[:3]
            
            top_peaks_data = []
            for i in top_indices:
                rel_idx = indices_relative[i]
                width_idx = widths_indices[i]
                
                # Absolute index in mono_amp spectrum
                abs_idx = lo + rel_idx
                
                top_peaks_data.append({
                    'rel_idx': rel_idx,
                    'abs_idx': abs_idx,
                    'magnitude': dat[rel_idx],
                    'width_indices': width_idx,
                    'rank': len(top_peaks_data) + 1
                })
    
        # Annotation parameters
        annotation_offset_y = np.max(dat) * 0.05 if len(dat) > 0 else 0.01
        
        for i, peak in enumerate(top_peaks_data):
            
            peak_bpm = peak['abs_idx'] * freqres
            peak_magnitude = peak['magnitude']
            
            # Convert width from indices to BPM
            width_bpm = peak['width_indices'] * freqres
            
            # Annotation text: BPM (Width BPM)
            text = f"{peak_bpm:.2f} BPM ({width_bpm:.2f})"
            
            # X position for plotting (BPM value)
            x_pos = peak_bpm
            
            # Adjust Y position slightly for visibility, alternating direction
            if i == 0:
                # Highest peak annotation placed slightly below the peak
                y_pos = peak_magnitude - annotation_offset_y
                va = 'top'
            else:
                # Other peaks placed slightly above
                y_pos = peak_magnitude + annotation_offset_y
                va = 'bottom'
            
            # Add text annotation
            plt.text(
                x_pos, 
                y_pos, 
                text, 
                fontsize=8, 
                ha='center', 
                va=va,
                color='red' if i == 0 else 'blue'
            )
            
            # Optionally mark the peak location
            plt.plot(x_pos, peak_magnitude, 'o', markersize=2, color='red' if i == 0 else 'blue')
    
    
        # --- 7. Final Plot Configuration ---
        
        # Filter ticks to only include those within the plotted range [start_bpm, end_bpm]
        
        final_tick_l = []
        final_tick_x_bpm = []
        
        for tx, tl in zip(tick_x, tick_l):
            bpm_val = tl
            # Use a small tolerance for floating point comparison
            if start_bpm - 1e-6 <= bpm_val <= end_bpm + 1e-6:
                final_tick_l.append(str(tl))
                final_tick_x_bpm.append(bpm_val)
                
        if final_tick_x_bpm:
            plt.xticks(final_tick_x_bpm, final_tick_l)
        
        plt.xlabel("frequency [BPM]")
        
        # Save the figure
        click.echo(output_path)
        plt.savefig(output_path, dpi=300)
    
    
    if __name__ == '__main__':
        cli()

if __name__ == '__main__':
    main()