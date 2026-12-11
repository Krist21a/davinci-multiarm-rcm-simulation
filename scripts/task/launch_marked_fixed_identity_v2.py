"""Keep the registered runner out of __main__, where the RPC client installs require()."""
import argparse

from marked_fixed_identity_v2 import execute


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-registered-batch', action='store_true', required=True)
    parser.parse_args(argv)
    return execute()


if __name__ == '__main__':
    raise SystemExit(main())
