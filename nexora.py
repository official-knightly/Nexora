from nexora.models.transformer import Nexora
from nexora.core.tensor import Value, softmax

def main():
    parser = argparse.ArgumentParser(description="Nexora scratch transformer")
    sub = parser.add_subparsers(dest="command",required=True)
    train = sub.add_parser("train")
    train.add_argument("text")
    train.add_argument("--vocab-size",type=int,default=256)
    train.add_argument("--batch-size",type=int,default=1)
    train.add_argument("--epochs",type=int,default=1)
    train.add_argument("--hidden",type=int,default=8)
    train.add_argument("--context",type=int,default=8)
    train.add_argument("--heads",type=int,default=2)
    train.add_argument("--layers",type=int,default=1)
    train.add_argument("--lr",type=float,default=0.01)
    gen = sub.add_parser("generate")
    gen.add_argument("prompt")
    gen.add_argument("--length",type=int,default=100)
    gen.add_argument("--temperature",type=float,default=1.)
    for p in (train,gen):
        p.add_argument("--checkpoint",default="nexora.json")
    args = parser.parse_args()
    try:
        if args.command=="train":
            text = Path(args.text).read_text(encoding="utf-8")
            tokenizer = Tokenizer.train(text, args.vocab_size)
            model = Nexora(tokenizer.vocab,args.hidden,args.context,args.heads,args.layers)
            model.tokenizer = tokenizer
            model.train(text,args.epochs,args.lr,args.batch_size)
            model.save(args.checkpoint)
        else:
            print(Nexora.load(args.checkpoint).generate(args.prompt,args.length,args.temperature))
    except (ValueError,OSError) as exc:
        parser.error(str(exc))


if __name__=="__main__":
    main()
