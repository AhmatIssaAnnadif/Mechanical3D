import os,re,csv,json,ast,hashlib,base64,html,shutil,statistics as st,subprocess as sp,zipfile
from pathlib import Path
from collections import Counter
from datetime import datetime,timezone
R=Path('.'); A=R/'REPORT_AUDIT'; E=A/'evidence'; F=A/'figures'
for d in (E,F):d.mkdir(parents=True,exist_ok=True)
def dump(p,d):p.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
def load(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def rows(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def writecsv(p,data,fields=None):
 with p.open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields or list(dict.fromkeys(k for r in data for k in r)));w.writeheader();w.writerows(data)
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rel(p):return p.as_posix()
def git(*x):return sp.run(['git',*x],capture_output=True,text=True,encoding='utf8',errors='replace').stdout
tracked=set(git('ls-files').splitlines())
inv=[]; sources=[]; asset=[]; digestreports=[]; checkpoints=[]; ex=[]; metrics=[]
for root,dirs,files in os.walk('.'):
 dirs[:]=sorted(d for d in dirs if Path(root,d)!=A and not Path(root,d).is_symlink())
 for name in sorted(files):
  p=Path(root,name); s=p.stat(); path=rel(p); suffix=p.suffix.lower(); parts=p.parts
  dep=parts[0]=='.venv'; internal='.git' in parts
  level='metadata'
  if not(dep or internal) and suffix in {'.png','.jpg','.jpeg','.webp','.svg','.ply','.obj','.stl','.mp4','.gif'}:
   if parts[0]!='data':asset.append(path)
  if not(dep or internal) and suffix=='.py':
   raw=p.read_bytes(); level='AST'
   try:
    t=ast.parse(raw); head=ast.get_docstring(t) or ''
    symbols='; '.join(n.name+':'+str(n.lineno)+(' ['+', '.join(m.name for m in n.body if isinstance(m,(ast.FunctionDef,ast.AsyncFunctionDef)))+']' if isinstance(n,ast.ClassDef) else '') for n in t.body if isinstance(n,(ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef)))
    imports='; '.join(ast.unparse(n) for n in t.body if isinstance(n,(ast.Import,ast.ImportFrom)))
    sources.append(dict(path=path,docstring=head.split('\n\n')[0],symbols=symbols,imports=imports))
   except (SyntaxError,UnicodeError):level='AST parse failed'
  if not(dep or internal) and suffix in {'.md','.txt','.toml','.yaml','.yml','.ipynb','.log'} and parts[0]!='data':
   t=p.read_text(encoding='utf-8-sig',errors='replace'); level='text indexed'
   if suffix=='.ipynb':
    sources.append(dict(path=path,docstring=' | '.join(''.join(c['source']).split('\n')[0] for c in json.loads(t)['cells']),symbols='',imports=''))
  if not(dep or internal) and suffix in {'.pt','.pth','.ckpt','.safetensors'}:
   level='SHA256 and container'
   members=None
   if zipfile.is_zipfile(p):
    with zipfile.ZipFile(p) as z: members=len(z.namelist())
   checkpoints.append(dict(path=path,bytes=s.st_size,sha256=sha(p),zip_members=members,declared_hash_matches=None))
  if not(dep or internal) and parts[0] in {'outputs','archive','configs'} and suffix=='.json' and ('report' in name or name in {'release.json','history.json','provenance.json','summary.json','config.json'} or 'smoke' in name):
   try:
    d=load(p); level='JSON parsed'
    if isinstance(d,dict):
     scalar={k:v for k,v in d.items() if isinstance(v,(int,float,bool)) or (isinstance(v,str) and k in {'status','caveats','torch','device','gpu','notes'})}
     digestreports.append(dict(path=path,sha256=sha(p),scalars=scalar,keys=list(d)))
     if name in {'report.json','release.json'} or 'smoke' in name or 'diagnostic' in name:
      ex.append(dict(evidence=path,experiment=p.parent.name if name in {'report.json','release.json'} else p.stem,status=d.get('status') or 'indisponible',date='2026-12-03 UTC' if any(re.match(r'20261203T',x) for x in parts) else 'indisponible',epochs=d.get('completed_epochs'),optimizer_steps=d.get('optimizer_steps'),device=d.get('device') if isinstance(d.get('device'),str) else d.get('provenance',{}).get('device'),scope=d.get('caveats') or ''))
   except (ValueError,TypeError):pass
  inv.append(dict(path=path,bytes=s.st_size,area=parts[0] if len(parts)>1 else '(root)',tracked=path in tracked,inspection=level))
def indices(p,rs):
 ds=Counter(r['category'] for r in rs); ids={r['sequence_id'] for r in rs}; roots={r.get('relative_path') or seqdirs.get(r['sequence_id']) for r in rs}; roots.discard(None)
 media=[Path(x)/n for x in roots for n in ('rgb_video.mp4','mask_video.mkv','depth_maps.h5','segmented_point_cloud.ply','sparse_point_cloud.ply')]
 existing=[p for p in media if p.is_file() and p.stat().st_size>0]
 vals={k:[float(r[k]) for r in rs if r.get(k) not in (None,'','nan')] for k in ('depth_min','depth_max','weighted_coverage','confidence_pixels','valid_pixels')}
 data=dict(path=p,sha256=sha(Path(p)),triplets=len(rs),sequences=len(ids),categories=dict(ds),category_unique_sequences={c:len({r['sequence_id'] for r in rs if r['category']==c}) for c in ds},origin=dict(Counter(r['origin'] for r in rs if 'origin'in r)),domain=dict(Counter(r['domain_group'] for r in rs if 'domain_group'in r)),unique_reference_frames=len({(r['sequence_id'],r['ref_frame']) for r in rs}),unique_views=len({(r['sequence_id'],r[k]) for r in rs for k in ('ref_frame','src1','src2')}),distinct_views_per_triplet=all(len({r[k] for k in ('ref_frame','src1','src2')})==3 for r in rs),media_probed=len(media),media_nonempty=len(existing),range_summary={k:dict(min=min(v),median=st.median(v),max=max(v)) for k,v in vals.items() if v},weights_below_095=sum(v<.95 for v in vals['weighted_coverage']) if vals['weighted_coverage'] else None)
 return data,ids
U='outputs/uco3d_mvs_train_extended_v1/'; S='outputs/skoltech3d_preflight_v1/'
D={}; ids={}
seqdirs={p.parent.name:rel(p.parent) for p in (R/'data/uco3d_training').rglob('rgb_video.mp4')}
for k,p in dict(base=U+'base.csv',extended_primary=U+'extended_primary.csv',train=U+'extended_all.csv',val='outputs/uco3d_mvs_eval_index_v1/val/triplets.csv',test='outputs/uco3d_mvs_eval_index_v2/test/triplets.csv').items():D[k],ids[k]=indices(p,rows(p))
skp=S+'mvs_triplets_ranges_v1/manifest.json'; sk=load(skp)['rows']; sc=Counter(r['scene'] for r in sk)
fg=load(S+'foreground_global_release_v1/manifest.json')['rows']
skdepth=load(S+'reference_depth_audit_v1/report.json')
def nonempty(p):return p.is_file() and p.stat().st_size>0
skstat=dict(path=skp,sha256=sha(Path(skp)),triplets=len(sk),scenes=dict(sc),unique_reference_views=len({(r['scene'],r['reference_view']) for r in sk}),distinct_views_per_triplet=all(len(set(r['view_ids']))==3 for r in sk),planes=dict(Counter(len(r['depth_range']['depth_values']) for r in sk)),range_origin=dict(Counter(r['depth_range']['range_origin'] for r in sk)),foreground_mode=dict(Counter(r['foreground_mode'] for r in fg)),reference_depth_report=S+'reference_depth_audit_v1/report.json',reference_depth_maps_verified_historically=skdepth['depth_maps_verified'],reference_depth_maps_present=sum(nonempty(Path(f"data/raw/skoltech3d/reference/addons/{r['scene']}/proj_depth/stl.clean_rec@tis_right.undist/{r['reference_view']:04d}.png")) for r in sk),rgb_files_present=sum(nonempty(Path(f"data/raw/skoltech3d/inputs/dataset/{r['scene']}/tis_right/rgb/undistorted/ambient@best/{r['reference_view']:04d}.png")) for r in sk))

dump(A/'dataset_statistics.json',dict(uco3d=D,split_intersections={f'{a}_{b}':len(ids[a]&ids[b]) for a,b in [('train','val'),('train','test'),('val','test')]},skoltech3d=skstat))
import sys
sys.path.insert(0,str(R.resolve()/'src'))
import torch
from mechanical3d.models.mvs import MechanicalMVS
m=MechanicalMVS()
pp=[dict(name=n,shape=list(p.shape),trainable=p.requires_grad,numel=p.numel()) for n,p in m.named_parameters()]
dump(A/'model_statistics.json',dict(method='CPU model instantiation, no forward or optimization',torch=torch.__version__,trainable_parameters=sum(p['numel'] for p in pp if p['trainable']),modules={n:sum(p.numel() for p in c.parameters() if p.requires_grad) for n,c in m.named_children()},parameters=pp))
C=Path('outputs/mechanical_mvs_core_v1')
byck={c['path']:c for c in checkpoints}
checks=[]
for rp in sorted(C.glob('*/*/report.json')):
 d=load(rp); run=rp.parent
 prov=d.get('provenance',{})
 hashes=prov.get('file_sha256',{})
 checks.append(dict(evidence=rel(rp),source_hashes_checked=len(hashes),source_hash_mismatches=[k for k,v in hashes.items() if not Path(k).is_file() or sha(Path(k))!=v]))
 for e in sorted(run.glob('epoch_*/summary.json')):
  a=load(e); v=a['validation']; t=a['training'] or {}; logged=a.get('checkpoint_sha256')
  ck=byck.get(rel(e.parent/'checkpoint.pt'))
  if ck:ck['declared_hash_matches']=ck['sha256']==logged
  vp=e.parent/'validation_samples.json'; vr=load(vp)
  w=e.parent/'windows.jsonl'; wins=[]
  if w.exists():
   with w.open(encoding='utf8') as f:wins=[json.loads(x) for x in f]
  checks.append(dict(evidence=rel(e),history_summary_exact_match=a in load(run/'history.json'),validation_rows=len(vr),validation_absrel_recomputed=st.mean([r['model']['absrel'] for r in vr if r['model']['count']]),uniform_absrel_recomputed=st.mean([r['uniform']['absrel'] for r in vr if r['uniform']['count']]),target_pixels_recomputed=sum(r['target_pixels'] for r in vr),prediction_target_pixels_recomputed=sum(r['prediction_target_pixels'] for r in vr),window_rows=len(wins),microbatches=sum(len(x['microbatches']) for x in wins),updates=sum(x['updated'] for x in wins),checkpoint_sha256_matches=ck['declared_hash_matches'] if ck else None))
  row=dict(run=run.parent.name,run_id=run.name,epoch=a['epoch'],split='synthetic_validation' if 'synthetic' in run.parent.name else 'uco3d_validation',optimizer_steps=a['optimizer_steps'],elapsed_seconds=a['elapsed_seconds'],coverage=v['coverage'],target_pixels=v['target_pixels'],in_range_target_pixels=v['in_range_target_pixels'],prediction_target_pixels=v['prediction_target_pixels'],evidence=rel(e))
  row.update({k:t.get(k) for k in ('windows','accepted','empty','overflows','updates','mean_accepted_microbatch_loss','peak_cuda_allocated_bytes','peak_cuda_reserved_bytes')})
  for k,tv in t.get('terms',{}).items():row[k+'_pooled_loss']=tv['pooled_loss']
  for k in ('model','uniform','model_in_range','uniform_in_range'):
   for q in ('absrel','rmse_relative','delta_125','nonempty_samples','valid_predictions'): row[k+'_'+q]=v[k][q]
  metrics.append(row)
for p in sorted(C.glob('overfit_v1/*/history.json')):
 d=load(p); report=load(p.parent/'report.json')
 for name,h in report['checkpoint_sha256'].items():
  ck=byck[rel(p.parent/name)]; ck['declared_hash_matches']=ck['sha256']==h
 for r in d:
  v=r['macro']; u=r['uniform_baseline']
  metrics.append(dict(run='overfit_v1',run_id=p.parent.name,epoch=r['epoch'],split='uco3d_train_diagnostic',optimizer_steps=r['optimizer_steps'],coverage=v['coverage'],model_absrel=v['absrel'],uniform_absrel=u['absrel'],model_rmse_relative=v['rmse_relative'],uniform_rmse_relative=u['rmse_relative'],model_delta_125=v['delta_125'],uniform_delta_125=u['delta_125'],overfit_supervised=v['supervised'],overfit_weighted_absrel=v['weighted_absrel'],evidence=rel(p)))
 for x in ex:
  if x['evidence']==rel(p.parent/'report.json'):
   x.update(epochs=report['epochs'],dataset='uCO3D Train, quatre triplets',duration_seconds=report['elapsed_seconds'],peak_cuda_reserved_bytes=report['peak_cuda_reserved_bytes'],amp=report['amp'])
for x in ex:
 p=Path(x['evidence'])
 if p.parent.parent.name in ('train_v1','train_synthetic_v1'):
  d=load(p); rr=[a for a in metrics if a['run_id']==p.parent.name]
  x.update(dataset='uCO3D Extended All + Val' if not d['synthetic'] else 'synthetic',duration_seconds=sum(a['elapsed_seconds'] for a in rr),peak_cuda_reserved_bytes=max((a['peak_cuda_reserved_bytes'] or 0) for a in rr),amp=d['provenance']['amp'])
def uw(r):return {k:('indisponible' if v is None else v) for k,v in r.items()}
fields=list(dict.fromkeys(k for r in metrics for k in r))
writecsv(A/'training_metrics.csv',[uw({k:r.get(k) for k in fields}) for r in metrics],fields)
exfields=list(dict.fromkeys(k for r in ex for k in r))
writecsv(A/'experiments.csv',[uw({k:r.get(k) or (r[k] if k in r and isinstance(r[k],(bool,int,float)) else None) for k in exfields}) for r in ex],exfields)
dump(E/'run_crosschecks.json',checks)
dump(E/'checkpoints.json',checkpoints)
dump(E/'report_catalog.json',digestreports)
dump(E/'visual_catalog.json',asset)
writecsv(E/'source_symbols.csv',sources)
from collections import defaultdict
groups=defaultdict(Counter)
for r in inv:groups[r['area']][r['inspection']]+=1
dump(E/'inventory_summary.json',dict(total=len(inv),by_inspection=dict(Counter(r['inspection'] for r in inv)),by_area=groups))
# Full paths of interpreter and repository internals are unnecessary in the distributable manifest.
writecsv(E/'project_file_inventory.csv',[r for r in inv if r['area']!='.venv' and '.git' not in Path(r['path']).parts and not re.search(r'(^|/)(\.env[^/]*|credentials[^/]*|secrets?[^/]*)($|/)',r['path'],re.I) and r['area']!='data'])
(E/'git_history.txt').write_text(git('log','--all','--date=iso-strict','--format=%h %ad %s','--stat')+'\n'+git('status','--short')+'\n'+git('-C','uco3d','log','-1','--format=%h %ad %s')+'\n'+git('-C','research/sk3d_data','log','-1','--format=%h %ad %s'),encoding='utf8')
gp=Path('outputs/dataset_demo/dataset_gallery.html'); fi=[]
def figure(name,original,what,limits,data=None):
 out=F/name
 if data is None:shutil.copyfile(original,out)
 else:out.write_bytes(data)
 fi.append((name,str(original),what,limits,sha(out)))
for i,sec in enumerate(gp.read_text(encoding='utf8').split('<section><h2>')[1:],1):
 title=html.unescape(sec.split('</h2>')[0])
 tags=re.findall(r'<img alt="([^"]*)" src="data:image/png;base64,([^"]+)">.*?<figcaption><b>.*?</b><br>(.*?)</figcaption>',sec,re.S)
 for j,(alt,data,desc) in enumerate(tags,1):
  figure(f'gallery_{i:02}_{j:02}.png',f'{gp.as_posix()} # section {i}, image {j}',title+' / '+html.unescape(alt)+' / '+html.unescape(desc),'PNG extrait à l’identique. Préparation des données ou référence du jeu.',base64.b64decode(data))
for pattern,what,limits in [
 ('research/**/selected_rgb_views/frame_019.png','uCO3D MOTOR, RGB de la sélection multivue','Exemple historique, aucune prédiction V1.'),
 ('research/**/selected_camera_positions_3d.png','uCO3D, positions caméra 3D des vues sélectionnées','Géométrie de capture et unités de scène.'),
 ('research/**/depth_diagnostics_zbuffer/frame_050.png','uCO3D, diagnostic de profondeur par Z-buffer','Diagnostic de projection issu de données de scène.'),
 ('research/**/geometry_audit_frame_099.png','uCO3D, audit de projection MOTOR','Vérification qualitative du pipeline historique.'),
 ('archive/**/reference_cloud.ply','Nuage de référence historique uCO3D','PLY d’origine, unités et provenance géométrique de la séquence historique.'),
 ('archive/**/reconstructed_depth.ply','Nuage obtenu par reprojection de profondeur historique','Reconstruction géométrique archivée avant V1, aucune métrique dimensionnelle.'),
 ('data/raw/skoltech3d/inputs/dataset/black_dewar/tis_right/rgb/undistorted/ambient@best/0000.png','RGB natif Skoltech3D black_dewar, caméra fixe du protocole','Vue originale acquise, variante rectifiée du fournisseur.'),
 ('archive/**/zbuffer_depth_comparison.png','Comparaison de profondeur au Z-buffer archivée','Comparaison géométrique historique.'),
 ('outputs/skoltech3d_preflight_v1/foreground_fresh_holdout_v1/annotations/black_dewar/0051/mask.png','Skoltech3D, annotation manuelle de silhouette','Référence de masque pour le pilote foreground.'),
 ('outputs/skoltech3d_preflight_v1/foreground_fresh_holdout_v1/predictions/black_dewar/0051/mask.png','Skoltech3D, masque propagé pour cette vue','Sortie foreground du pilote, pas une sortie de profondeur.'),
 ('outputs/skoltech3d_preflight_v1/foreground_roi_fallback_v1/sheets/black_dewar/page_1.png','Skoltech3D, planche du fallback ROI','ROI consultative, fond possible.')]:
 for p in sorted(R.glob(pattern))[:1]:figure(f'original_{len(fi)+1:02}_{p.name}',rel(p),what,limits)
# Plot derived solely from logged data, labeled as reconstructed.
rr=[m for m in metrics if m['run']=='train_v1']
import tempfile
mpl_config=tempfile.TemporaryDirectory(prefix='mechanical3d_audit_mpl_')
os.environ['MPLCONFIGDIR']=mpl_config.name
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axs=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
ep=[r['epoch'] for r in rr]
axs[0].plot(ep,[r['model_absrel'] for r in rr],marker='o',label='MechanicalMVS V1')
axs[0].plot(ep,[r['uniform_absrel'] for r in rr],linestyle='--',label='Plans uniformes')
axs[0].set(xlabel='\u00c9poque',ylabel='AbsRel macro',xticks=ep,title='Validation uCO3D (449 triplets)')
axs[0].legend()
axs[1].plot(ep[1:],[r['mean_accepted_microbatch_loss'] for r in rr[1:]],marker='o',color='#177c65')
axs[1].set(xlabel='\u00c9poque',ylabel='Loss moyenne par microbatch',xticks=ep[1:],title='Entraînement uCO3D')
for ax in axs:ax.grid(alpha=.22)
fig.suptitle('Graphiques reconstruits à partir des journaux du 3 décembre 2026')
import io
buf=io.BytesIO();fig.savefig(buf,format='png',dpi=155);plt.close(fig)
figure('v1_courbes_reconstruites.png','outputs/mechanical_mvs_core_v1/train_v1/20261203T171643_588694Z/history.json','AbsRel validation et loss d’entraînement','Graphique reconstruit. Validation pseudo-depth, aucune mesure indépendante.',buf.getvalue())
# Selected reproducibility evidence with paths retained. Exclude data identities and machine-local paths where feasible.
for p in [*C.glob('*.json'),*C.glob('train_v1/*/epoch_*/summary.json'),*C.glob('train_synthetic_v1/*/epoch_*/summary.json'),Path('configs/train_v1.json'),Path('configs/overfit_v1.json')]:
 dst=E/'selected'/p;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dst)
(A/'14_FIGURE_INDEX.md').write_text('# Figures récupérées\n\n'+str(len(fi))+' fichiers. Les PNG intégrés à la galerie ont été décodés à l’identique. Le graphique reconstruit est identifié dans le tableau.\n\n| Figure | Original | Signification / expérience | Limites | SHA-256 |\n|---|---|---|---|---|\n'+'\n'.join(f'| [{n}](figures/{n}) | {o} | {w.replace("|","/")} | {l} | {h} |' for n,o,w,l,h in fi)+'\n\nAucune visualisation de prédiction de profondeur, confiance ou incertitude de MechanicalMVS V1, courbe d’entraînement originale ou reconstruction 3D de V1 repérée dans les répertoires de runs. Les projections et références historiques ont leur provenance propre.\n',encoding='utf8')
print('INVENTORY',len(inv),len(sources),len(digestreports),len(asset),len(fi),len(checkpoints))
print('DATA',[(k,v['triplets'],v['sequences'],v['media_probed'],v['media_nonempty']) for k,v in D.items()],skstat)
print('METRICS',[(m['run'],m['epoch'],m['model_absrel'],m['optimizer_steps']) for m in metrics])

