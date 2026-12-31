"""Nexora advanced CPU reference workflows."""
import argparse
from pathlib import Path
from nexora.models.transformer import Nexora
from nexora.advanced import (quantize, load_quantized, OutputLoRA,
                            FullModelLoRA, QLoRA)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="cmd",required=True)
    q=sub.add_parser("quantize")
    q.add_argument("source"); q.add_argument("output"); q.add_argument("--bits",type=int,choices=[4,8],default=8)
    t=sub.add_parser("lora-train")
    t.add_argument("checkpoint"); t.add_argument("text"); t.add_argument("adapter")
    t.add_argument("--rank",type=int,default=2); t.add_argument("--alpha",type=float,default=4.)
    t.add_argument("--epochs",type=int,default=1); t.add_argument("--lr",type=float,default=0.01)
    for command in ("full-lora-train", "qlora-train"):
        ft=sub.add_parser(command)
        ft.add_argument("checkpoint"); ft.add_argument("text"); ft.add_argument("adapter")
        ft.add_argument("--rank",type=int,default=2); ft.add_argument("--alpha",type=float,default=4.)
        ft.add_argument("--epochs",type=int,default=1); ft.add_argument("--lr",type=float,default=0.01)
        ft.add_argument("--batch-size",type=int,default=1)
        ft.add_argument("--accumulation-steps",type=int,default=1)
        ft.add_argument("--grad-clip",type=float,default=1.0)
    g=sub.add_parser("generate")
    g.add_argument("checkpoint"); g.add_argument("prompt"); g.add_argument("--quantized",action="store_true")
    g.add_argument("--adapter"); g.add_argument("--adapter-type",choices=["output","full","qlora"],default="output")
    g.add_argument("--length",type=int,default=50); g.add_argument("--temperature",type=float,default=1.)
    m=sub.add_parser("merge")
    m.add_argument("checkpoint"); m.add_argument("adapter"); m.add_argument("output")
    m.add_argument("--adapter-type",choices=["output","full","qlora"],default="output")
    a=p.parse_args()
    try:
        if a.cmd=="quantize":
            quantize(a.source,a.output,a.bits)
        elif a.cmd=="lora-train":
            model=Nexora.load(a.checkpoint)
            adapter=OutputLoRA(model,a.rank,a.alpha)
            adapter.train(Path(a.text).read_text(encoding="utf-8"),a.epochs,a.lr)
            adapter.save(a.adapter)
        elif a.cmd in ("full-lora-train", "qlora-train"):
            if a.cmd == "qlora-train":
                model=load_quantized(a.checkpoint)
                adapter=QLoRA(model,a.rank,a.alpha)
            else:
                model=Nexora.load(a.checkpoint)
                adapter=FullModelLoRA(model,a.rank,a.alpha)
            adapter.train(Path(a.text).read_text(encoding="utf-8"),a.epochs,a.lr,
                          a.batch_size,a.accumulation_steps,a.grad_clip)
            adapter.save(a.adapter)
        elif a.cmd=="merge":
            model=load_quantized(a.checkpoint) if a.adapter_type == "qlora" else Nexora.load(a.checkpoint)
            if a.adapter_type == "output":
                adapter=OutputLoRA.load(model,a.adapter)
            elif a.adapter_type == "qlora":
                adapter=QLoRA.load(model,a.adapter)
            else:
                adapter=FullModelLoRA.load(model,a.adapter)
            adapter.merge().save(a.output)
        else:
            model=load_quantized(a.checkpoint) if a.quantized else Nexora.load(a.checkpoint)
            if a.adapter:
                if a.adapter_type == "output":
                    model=OutputLoRA.load(model,a.adapter).merge()
                elif a.adapter_type == "qlora":
                    print(QLoRA.load(model,a.adapter).generate(a.prompt,a.length,a.temperature))
                    return
                else:
                    print(FullModelLoRA.load(model,a.adapter).generate(a.prompt,a.length,a.temperature))
                    return
            print(model.generate(a.prompt,a.length,a.temperature))
    except (ValueError,OSError,KeyError) as exc:
        p.error(str(exc))
if __name__=="__main__":
    main()
