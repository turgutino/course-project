"""Command-line interface for routerkit (`routerkit serve`, `routerkit presets`)."""

from __future__ import annotations

import argparse
from dotenv import load_dotenv

from .serve import ProxyRouter, create_server, get_builtin_presets, load_tiers_from_toml


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(
        prog="routerkit",
        description="Cost-aware & uncertainty-calibrated High-Level Decision Model proxy.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("presets", help="List built-in multi-model provider presets.")

    p_serve = sub.add_parser("serve", help="Start the OpenAI-compatible routing proxy.")
    p_serve.add_argument(
        "--preset",
        type=str,
        default="openai",
        choices=sorted(get_builtin_presets().keys()),
        help="Built-in multi-model preset (ignored if --config is set).",
    )
    p_serve.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to custom endpoints TOML file.",
    )
    p_serve.add_argument("--host", type=str, default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument(
        "--logprob-threshold",
        type=float,
        default=0.80,
        help="Minimum semantic-token logprob confidence to keep a cheaper tier.",
    )

    args = parser.parse_args()

    if args.command == "presets":
        presets = get_builtin_presets()
        for name, tiers in presets.items():
            chain = " -> ".join(
                f"{t.name} (${t.input_price_per_1m:.3f}/${t.output_price_per_1m:.3f})"
                for t in tiers
            )
            print(f"{name:24s} | env={tiers[0].api_key_env:18s} | {chain}")
        return

    if args.command == "serve":
        if args.config:
            tiers = load_tiers_from_toml(args.config)
            preset_name = f"config:{args.config}"
        else:
            tiers = get_builtin_presets()[args.preset]
            preset_name = args.preset

        router = ProxyRouter(
            tiers=tiers,
            logprob_threshold=args.logprob_threshold,
            preset_name=preset_name,
        )
        server = create_server(router, host=args.host, port=args.port)
        chain = " -> ".join(t.name for t in tiers)
        print(f"routerkit proxy listening on http://{args.host}:{args.port}/v1")
        print(f"  preset : {preset_name}")
        print(f"  tiers  : {chain}")
        print(f"  usage  : OPENAI_BASE_URL=http://{args.host}:{args.port}/v1  model=routerkit-auto")
        print(f"  stats  : http://{args.host}:{args.port}/stats")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down routerkit proxy.")
        finally:
            server.server_close()


if __name__ == "__main__":
    main()
