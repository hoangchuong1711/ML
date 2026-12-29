"""Đọc đúng các lớp trong notebook, chạy độc lập với dữ liệu và training."""
from pathlib import Path
import sys, json, time, argparse, contextlib, io, statistics
from itertools import islice
ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout,'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
def read_cells():
    nb = json.loads((ROOT/'FinalProject_CIFAR10.ipynb').read_text('utf-8'))
    cells = {c['id']:''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code'}
    practice = json.loads((ROOT/'On_tap_CNN_CIFAR10.ipynb').read_text('utf-8'))
    cells['checks'] = next(''.join(c['source']) for c in practice['cells'] if c['id']=='checks')
    return cells
def real_batches(scope, net, loader, testloader, steps):
    """Thử trên ảnh thật, chỉ giữ thời gian và trạng thái. Không lưu trọng số."""
    torch=scope['torch']
    device=scope['device']
    m=scope['copy'].deepcopy(net).train()
    opt=torch.optim.SGD(m.parameters(),lr=scope['LR'],momentum=scope['MOMENTUM'])
    loss_fn=torch.nn.CrossEntropyLoss()
    times=[]
    if device.type=='cuda':
        torch.cuda.synchronize()
    start=time.perf_counter()
    for n,(x,y) in enumerate(islice(loader,steps+3),1):
        assert list(x.shape)==[4,3,32,32] and x.min()>=-1 and x.max()<=1
        opt.zero_grad(set_to_none=True)
        loss=loss_fn(m(x.to(device)),y.to(device))
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
        if device.type=='cuda':
            torch.cuda.synchronize()
        end=time.perf_counter()
        if n>3:
            times.append(end-start)
        start=end
    assert len(times)==steps
    m.eval()
    with torch.no_grad():
        x,y=next(iter(testloader))
        logits=m(x.to(device))
        assert list(logits.shape)==[4,10] and torch.isfinite(logits).all()
    median=statistics.median(times)
    print(f'CIFAR-10 PASS | {steps}+3 batch train | 1 batch test | {median*1000:.1f} ms/batch')
    return dict(warmup=3,steps=steps,median=median,seconds=times,eval_batches=1)

def run():
    args=argparse.ArgumentParser()
    args.add_argument('--model',type=int,choices=(1,2,3))
    args.add_argument('--real-batches',type=int,default=0,help='Thử ngắn trên CIFAR-10 trong data/, cộng 3 bước làm nóng')
    args.add_argument('--benchmark',type=int,default=0,help='Số bước ngẫu nhiên B=4 sau 3 lần làm nóng')
    a=args.parse_args()
    cells=read_cells()
    scope={'__name__':'__main__'}
    for key,src in cells.items():
        compile(src,key,'exec')
    for key in ('setup','checks','model1','model2','model3'):
        exec(cells[key],scope)
    torch=scope['torch']
    device=scope['device']
    torch.manual_seed(42)
    if a.real_batches:
        if not 1<=a.real_batches<=100:
            args.error('Chọn từ 1 đến 100 batch để thử nhanh.')
        import os
        os.chdir(ROOT)
        exec(cells['data'],scope)
        scope['trainloader'] = scope['make_loader'](True)
        scope['testloader'] = scope['make_loader'](False)
    out={}
    for i in ([a.model] if a.model else (1,2,3)):
        net=scope[f'Model{i}']().to(device)
        with contextlib.redirect_stdout(io.StringIO()) as txt:
            scope['show_summary'](net)
        assert 'Total params' in txt.getvalue()
        rows=[scope['test_model'](net,debug=b==4,batch=b,strict=True) for b in (1,4,8)]
        expected=scope['TARGET'][i]
        for b,r in zip((1,4,8),rows):
            assert r['total']==r['trainable'] and not r['missing']
            assert all(s[0]==b for _,s in r['rows'])
            assert list(r['rows'][-1][1])==[b,10]
            actual=tuple(r['counts'].get(k,0) for k in ('Conv3','Conv5','Pool','Cat','Add','FC'))
            assert all(a>=t for a,t in zip(actual[:2],expected[:2])) and actual[2:]==expected[2:6]
            assert expected[6]*10**6<=r['total']<=expected[7]*10**6
            r['checks'].update({'Forward':True,'Trainable':True,'Cat/Add shape':True,
                               'Loss finite':bool(torch.isfinite(torch.tensor(r['loss']))),
                               'Gradients':not r['missing']})
            assert all(r['checks'].values())
        print('Yêu cầu | B=1 | B=4 | B=8')
        for key in rows[0]['checks']:
            print(key,' | ',' | '.join('PASS' if r['checks'][key] else 'FAIL' for r in rows))
        print('Accuracy chính thức | NOT TESTED (dùng notebook sau 10–50 epoch)')
        out[i]={'summary':True,'tests':rows}
        if a.real_batches:
            out[i]['cifar10']=real_batches(scope,net,scope['trainloader'],scope['testloader'],a.real_batches)
        if a.benchmark>0:
            def sync():
                if device.type=='cuda':torch.cuda.synchronize()
            x=torch.randn(4,3,32,32,device=device)
            labels=torch.tensor([0,3,6,9],device=device)
            opt=torch.optim.SGD(net.parameters(),lr=.001,momentum=.9)
            loss_fn=torch.nn.CrossEntropyLoss()
            elapsed=[]
            for k in range(3+a.benchmark):
                sync()
                t=time.perf_counter()
                opt.zero_grad(set_to_none=True)
                loss=loss_fn(net(x),labels)
                loss.backward()
                opt.step()
                sync()
                if k>=3:elapsed.append(time.perf_counter()-t)
                assert torch.isfinite(loss)
            middle=statistics.median(elapsed)
            print(f'Thử CPU/GPU {device}: {middle*1000:.1f} ms/batch, xấp xỉ {middle*125000/3600:.2f} h/10 epoch, chưa tính I/O.')
            out[i].update(seconds=elapsed,median=middle)
    folder=ROOT/'results'
    folder.mkdir(exist_ok=True)
    file=folder/('checks'+(str(a.model) if a.model else '')+'.json')
    file.write_text(json.dumps(dict(device=str(device),torch=str(torch.__version__),threads=torch.get_num_threads(),models=out),ensure_ascii=False,indent=2),'utf8')
    print('PASS',file)
if __name__=='__main__':
    run()

