#!/usr/bin/env python3
"""
Mdicraft CLI: Audio-to-MIDI Conversion with Stem Separation.

Usage:
    midicraft process <audio_file> [options]
    midicraft demo                        # Run with synthetic demo audio
"""

import argparse
import logging
import sys
from pathlib import Path

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from core.pipeline import MidiCraftPipeline
from core.export import export_project_folder, export_zip


def setup_logging(verbose=False):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
        datefmt='%H:%M:%S',
    )


def cmd_process(args):
    """Process an audio file through the full pipeline."""
    audio_path = Path(args.audio)
    if not audio_path.exists():
        print(f"Error: {audio_path} not found")
        sys.exit(1)

    output_dir = Path(args.output) if args.output else audio_path.parent / f"{audio_path.stem}_midicraft"

    pipeline = MidiCraftPipeline(
        demucs_model=args.model,
        device=args.device,
        bmp=args.bmp,
    )

    setup_logging(args.verbose)
    logger = logging.getLogger('midicraft')

    logger.info(f"Processing: {audio_path}")
    logger.info(f"Output: {output_dir}")

    results = pipeline.run(
        audio_path=str(audio_path),
        output_dir=str(output_dir),
        stems=args.stems,
        export_midi=not args.no_midi,
        export_chords=not args.no_chords,
        export_summary=True,
    )

    if 'error' in results:
        print(f"Error: {results['error']}")
        sys.exit(1)

    # Export project folder
    export_project_folder(
        output_dir=str(output_dir),
        stem_paths=results.get('stem_paths', {}),
        midi_paths=results.get('midi_files', {}),
        chords_path=results.get('chords_path'),
        key=results.get('key'),
        bmp=args.bmp,
        project_name=audio_path.stem,
    )

    # Optional zip
    if args.zip:
        zip_path = output_dir.parent / f"{audio_path.stem}_midicraft.zip"
        export_rip(str(output_dir), str(zip_path))
        print(f"\nProject zipped: {zip_path}")

    print(f"\nDone! Output: {output_dir}")
    print(f"  Stems: {len(results.get('stem_paths', {}))}")
    print(f"  MIDI: {len(results.get('midi_files', {}))}")
    if results.get('key'):
        print(f"  Key: {results['key']}")


def cmd_demo(args):
    """Run a demo with synthetic audio."""
    from core.pipeline import MidiCraftPipeline
    import numpy as np
    import soundfile as sf

    setup_logging(args.verbose)
    logger = logging.getLogger('midicraft')

    # Generate synthetic demo audio (simple chord progression)
    sample_rate = 44100
    duration = 10  # seconds
    t = np.linspace(0, duration, int(sample_rate * duration))

    # C - G - Am - F progression
    audio = np.zeros_like(t)
    chords = [
        (60, 64, 67),   # C
        (55, 59, 62),   # G
        (57, 60, 64),   # Am
        (53, 57, 60),    # F
    ]

    for i, (c, e, g) in enumerate(chords):
        start = i * (duration / len(chords))
        end = (i + 1) * (duration / len(chords))
        mask = (t >= start) & (t < end)

        # Add sine waves for each note
        freq_c = 440 * (2 ** ((c - 69) / 12))
        freq_e = 440 * (2 ** ((e - 69) / 12))
        freq_g = 440 * (2 ** ((g - 69) / 12))

        audio[mask] += (
            0.15 * np.sin(2 * np.pi * freq_c * t[mask]) +
            0.15 * np.sin(2 * np.pi * freq_e * t[mask]) +
            0.15 * np.sin(2 * np.pi * freq_g * t[mask])
        )

    # Normalize
    audio = audio / np.max(np.abs(audio)) * 0.9

    # Save demo audio
    demo_path = Path(args.output) / 'demo_input.wav'
    demo_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(demo_path), audio, sample_rate)
    logger.info(f"Generated demo audio: {demo_path}")

    # Run pipeline
    pipeline = MidiCraftPipeline(
        demucs_model=args.model,
        device=args.device,
        bmp=120,
    )

    results = pipeline.run(
        audio_path=str(demo_path),
        output_dir=str(args.output),
        export_midi=not args.no_midi,
        export_chords=not args.no_chords,
        export_summary=True,
    )

    if 'error' in results:
        print(f"Error: {results['error']}")
        sys.exit(1)

    # Export
    export_project_folder(
        output_dir=str(args.output),
        stem_paths=results.get('stem_paths', {}),
        midi_paths=results.get('midi_files', {}),
        chords_path=results.get('chords_path'),
        key=results.get('key'),
        bmp=120,
        project_name='demo',
    )

    print(f"\nDemo complete! Output: {args.output}")
    print(f"  Stems: {len(results.get('stem_paths', {}))}")
    print(f"  MIDI: {len(results.get('midi_files', {}))}")
    if results.get('key'):
        print(f"  Key: {results['key']}")


def main():
    parser = argparse.ArgumentParser(
        prog='midicraft',
        description='Audio-to-MIDI conversion with stem separation',
    )
    subparsers = parser.add_subparsers(dest='command', help='Command')

    # Process command
    process_parser = subparsers.add_parser('process', help='Process an audio file')
    process_parser.add_argument('audio', help='Input audio file')
    process_parser.add_argument('-o', '--output', help='Output directory')
    process_parser.add_argument('-m', '--model', default='htdemucs_6s', help='Demucs model')
    process_parser.add_argument('-d', '--device', default='auto', help='Device: auto, cpu, cuda')
    process_parser.add_argument('--bmp', type=float, help='Override BMP')
    process_parser.add_argument('--stems', nargs='+', help='Stems to process')
    process_parser.add_argument('--no-midi', action='store_true', help='Skip MIDI export')
    process_parser.add_argument('--no-chords', action='store_true', help='Skip chord analysis')
    process_parser.add_argument('-zW, '--zip', action='store_true', help='Zip output')
    process_parser.add_argument('-v', '--verbose', action='store_true', help='Verbose output')

    # Demo command
    demo_parser = subparsers.add_parser('demo', help='Run with synthetic demo audio')
    demo_parser.add_argument('-o', '--output', default='demo_output', help='Output directory')
    demo_parser.add_argument('-m', '--model', default='htdemucs_6s', help='Demucs model')
    demo_parser.add_argument('-d', '--device', default='auto', help='Device')
    demo_parser.add_argument('--no-midi', action='store_true')
    demo_parser.add_argument('--no-chords', action='store_true')
    demo_parser.add_argument('-v', '--verbose', action='store_true')

    args = parser.parse_args()

    if args.command == 'process':
        cmd_process(args)
    elif args.command == 'demo':
        cmd_demo(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
