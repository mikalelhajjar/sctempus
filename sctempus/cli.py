"""
scTempus CLI — Command-line interface.
"""

import argparse
import sys


def main():
    parser = argparse.ArgumentParser(
        prog='sctempus',
        description='scTempus: Hierarchical multi-task deep learning for '
                    'Hierarchical multi-task deep learning for single-cell transcriptomics'
    )
    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    # run command
    run_parser = subparsers.add_parser('run', help='Run the scTempus pipeline')
    run_parser.add_argument('--config', required=True, type=str,
                           help='Path to YAML config file')
    run_parser.add_argument('--output-dir', type=str, default=None,
                           help='Output directory (overrides config)')
    run_parser.add_argument('--phases', type=str, default=None,
                           help='Comma-separated phases to run (e.g., 1,2,3)')

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    if args.command == 'run':
        from sctempus.context import RunContext
        from sctempus.pipeline import run_pipeline

        ctx = RunContext(args.config, output_dir=args.output_dir)

        phases = None
        if args.phases:
            phases = [int(p.strip()) for p in args.phases.split(',')]

        run_pipeline(ctx, phases=phases)


if __name__ == '__main__':
    main()
