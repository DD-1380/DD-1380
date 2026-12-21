"""Start the queue. Production passes a CA certificate; TLS 1.2 is the minimum."""

from __future__ import annotations

import argparse

from tccc_queue.server import serve
from tccc_queue.worker import library_worker


def main() -> None:
    parser = argparse.ArgumentParser(description="Queue TCCC card images and return the card JSON.")
    parser.add_argument("--form", required=True, help="Path to the form definition the pages are aligned to.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8443)
    parser.add_argument("--cert", help="TLS certificate from a trusted CA.")
    parser.add_argument("--key", help="Private key for --cert.")
    parser.add_argument("--checkbox", help="Checkbox model file. Omit to queue pages without checkbox marks.")
    parser.add_argument("--text", help="Text reader directory. Omit to queue pages without handwriting.")
    parser.add_argument("--insecure", action="store_true", help="Serve without TLS. For a local check only.")
    args = parser.parse_args()
    if not args.insecure and not (args.cert and args.key):
        parser.error("Pass --cert and --key. TLS 1.2 or newer is required; --insecure is only for a local check.")
    classifier = reader = None
    if args.checkbox:
        from dd1380.readers.keras import legacy_cnn_manifest, load_keras_classifier

        classifier = load_keras_classifier(args.checkbox, legacy_cnn_manifest())
    if args.text:
        from dd1380.readers.trocr import TrocrTextModel

        reader = TrocrTextModel(args.text, batch_size=4)
    server = serve(
        library_worker(args.form, classifier, reader),
        args.host,
        args.port,
        certfile=args.cert,
        keyfile=args.key,
    )
    print(f"listening on {args.host}:{server.server_address[1]}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
