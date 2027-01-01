import argparse
from pathlib import Path
from nexora import __version__
from tokenizer import Tokenizer
from nexora.models.transformer import Nexora

def main():
    parser = argparse.ArgumentParser(description="Nexora scratch transformer")
    parser.add_argument("--version", action="version", version=f"Nexora {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("text")
    for name, default in [("vocab-size",256),("batch-size",1),("epochs",1),("hidden",8),("context",8),("heads",2),("layers",1)]:
        t.add_argument("--"+name,type=int,default=default)
    t.add_argument("--lr",type=float,default=0.01)
    t.add_argument("--kv-heads",type=int,default=None)
    t.add_argument("--accumulation-steps",type=int,default=1)
    t.add_argument("--grad-clip",type=float,default=1.0)
    t.add_argument("--schedule",choices=["cosine","linear","constant"],default="cosine")
    t.add_argument("--warmup-steps",type=int,default=0)
    t.add_argument("--min-lr",type=float,default=0.0)
    t.add_argument("--validation-text",default=None)
    t.add_argument("--resume",action="store_true")
    g = sub.add_parser("generate")
    g.add_argument("prompt")
    g.add_argument("--length",type=int,default=100)
    g.add_argument("--temperature",type=float,default=1.)
    g.add_argument("--top-k",type=int,default=0)
    g.add_argument("--top-p",type=float,default=1.0)
    g.add_argument("--repetition-penalty",type=float,default=1.0)
    g.add_argument("--seed",type=int,default=None)
    b = sub.add_parser("benchmark")
    b.add_argument("prompt")
    b.add_argument("--steps",type=int,default=100)
    b.add_argument("--warmup",type=int,default=5)
    for p in (t,g,b):
        p.add_argument("--checkpoint",default="nexora.json")
    args = parser.parse_args()
    try:
        if args.command == "train":
            text = Path(args.text).read_text(encoding="utf-8")
            validation_text = (Path(args.validation_text).read_text(encoding="utf-8")
                               if args.validation_text else None)
            if args.resume:
                model = Nexora.load(args.checkpoint)
            else:
                tok = Tokenizer.train(text,args.vocab_size)
                model = Nexora(tok.vocab,args.hidden,args.context,args.heads,args.layers,
                               kv_heads=args.kv_heads)
                model.tokenizer = tok
            model.train(
                text, args.epochs, args.lr, args.batch_size,
                args.accumulation_steps, args.grad_clip, args.schedule,
                args.warmup_steps, args.min_lr,
                validation_text=validation_text, checkpoint_path=args.checkpoint,
            )
        elif args.command == "generate":
            print(Nexora.load(args.checkpoint).generate(args.prompt,args.length,args.temperature,
                top_k=args.top_k, top_p=args.top_p, repetition_penalty=args.repetition_penalty, seed=args.seed))
        else:
            from nexora.inference.benchmark import benchmark_inference
            model = Nexora.load(args.checkpoint)
            print(benchmark_inference(model, args.prompt, steps=args.steps, warmup=args.warmup))
    except (ValueError,OSError,KeyError) as exc:
        parser.error(str(exc))

if __name__ == "__main__":
    main()
