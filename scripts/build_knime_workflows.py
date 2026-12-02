"""Build 3 KNWF archives from a genuine, reset, single-node KNIME template.
The template must be exported from the user's KNIME version with one modern
Python Script node (0 input tables, 1 output table), and the marker in its script.
This script does not simulate KNIME's proprietary settings schema.
"""
from pathlib import Path, PurePosixPath
import argparse, zipfile, re, html, xml.etree.ElementTree as ET
from experiment_core import TASKS
MARKER='CT999_TEMPLATE_MARKER'
ROOT=Path(__file__).resolve().parent.parent
p=argparse.ArgumentParser();p.add_argument('--template',type=Path,required=True);p.add_argument('--data-dir',type=Path,default=ROOT/'data_private');p.add_argument('--out-dir',type=Path,default=ROOT/'workflows');a=p.parse_args()
with zipfile.ZipFile(a.template) as z:
    files={i.filename:z.read(i) for i in z.infolist() if not i.is_dir()}
if any(PurePosixPath(n).is_absolute() or '..' in PurePosixPath(n).parts for n in files):raise ValueError('Unsafe archive paths')
roots=[n for n in files if PurePosixPath(n).name=='workflow.knime']
if len(roots)!=1:raise ValueError('Template must contain exactly one workflow, without components/metanodes')
root=PurePosixPath(roots[0]).parent
settings=[n for n in files if PurePosixPath(n).name=='settings.xml' and MARKER.encode() in files[n]]
if len(settings)!=1:raise ValueError('Exactly one node settings.xml with CT999_TEMPLATE_MARKER required. Export a reset Python Script node with 0 table inputs and 1 table output.')
node=settings[0]; xml=files[node].decode('utf-8-sig')
# Preserve the source KNIME XML schema and all other settings verbatim.
pattern=re.compile(r'(?P<pre>\bvalue\s*=\s*")(?P<val>[^"<>]*'+MARKER+r'[^"<>]*)(?P<post>")',re.S)
if len(list(pattern.finditer(xml)))!=1:raise ValueError('Unsupported script serialization in template; paste the node script manually instead')
a.out_dir.mkdir(parents=True,exist_ok=True)
for name,spec in TASKS.items():
    csv=(a.data_dir/spec['file']).resolve(strict=True)
    code=(ROOT/'knime_nodes'/f'{name}_Standalone.py').read_text(encoding='utf8')
    code,n=re.subn(r'^CT999_CSV_PATH = .*$',lambda _:f'CT999_CSV_PATH = {str(csv)!r}',code,count=1,flags=re.M)
    assert n==1;compile(code,'<node>','exec')
    escaped=html.escape(code,quote=True).replace('\n','&#10;').replace('\r','&#13;').replace('\t','&#9;')
    patched=pattern.sub(lambda m:m['pre']+escaped+m['post'],xml,count=1)
    parsed=ET.fromstring(patched); assert any(e.attrib.get('value')==code for e in parsed.iter()),'Script verification failed'
    dest=a.out_dir/f'CT999_{name}.knwf'
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for path,data in files.items():
            rel=PurePosixPath(path).relative_to(root)
            z.writestr(str(PurePosixPath(dest.stem)/rel),patched.encode('utf-8') if path==node else data)
    with zipfile.ZipFile(dest) as z: assert z.testzip() is None
    print(dest)
print('Archive/XML checks passed; import and Execute in the same KNIME version to validate.')
