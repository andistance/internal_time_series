"""Convenience entry point; output paths and metrics stay in evaluation.py."""
if __package__:
    from .evaluation import build_parser, main
else:
    from evaluation import build_parser, main


if __name__ == '__main__':
    parser = build_parser()
    parser.set_defaults(eval_backend='transformer_multi_signal')
    main(parser.parse_args())
