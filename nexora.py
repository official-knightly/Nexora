import argparse
from pathlib import Path
from tokenizer import Tokenizer
from nexora.models.transformer import Nexora

def main():
    parser = argparse.ArgumentParser(description="Nexora scratch transformer")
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
    g = sub.add_parser("generate")
    g.add_argument("prompt")
    g.add_argument("--length",type=int,default=100)
    g.add_argument("--temperature",type=float,default=1.)
    g.add_argument("--top-k",type=int,default=None,help="Keep only the top K next-token candidates")
    g.add_argument("--top-p",type=float,default=1.0,help="Nucleus sampling probability threshold")
    g.add_argument("--repetition-penalty",type=float,default=1.0,help="Penalize tokens in the recent 64-token window")
    for p in (t,g):
        p.add_argument("--checkpoint",default="nexora.json")
    args = parser.parse_args()
    try:
        if args.command == "train":
            text = Path(args.text).read_text(encoding="utf-8")
            tok = Tokenizer.train(text,args.vocab_size)
            model = Nexora(tok.vocab,args.hidden,args.context,args.heads,args.layers,
                           kv_heads=args.kv_heads)
            model.tokenizer = tok
            model.train(text,args.epochs,args.lr,args.batch_size,
                        args.accumulation_steps,args.grad_clip,args.schedule,
                        args.warmup_steps,args.min_lr)
            model.save(args.checkpoint)
        else:
            print(Nexora.load(args.checkpoint).generate(
                args.prompt,args.length,args.temperature,args.top_k,args.top_p,
                args.repetition_penalty))
    except (ValueError,OSError) as exc:
        parser.error(str(exc))

if __name__ == "__main__":
    main()
