"""Export a disposable three-PR build tree with only the Base packed-reader delta."""
import argparse
import os
from pathlib import Path
import re
import subprocess

THREE = 'f28db015ac04c57ecf2be3aef7de5a6b27c4f70c'
BASE = '5c4a77dfcf500084038dd8dd17913f25cba865ef'


def export(repo, revision, directory, expected=None):
    directory = directory.resolve()
    directory.mkdir()
    env = dict(os.environ, GIT_INDEX_FILE=str(directory/'source.index'))

    def git(*args, data=None):
        return subprocess.run(['git','-C',str(repo),*args], input=data, check=True,
                              stdout=subprocess.PIPE, env=env).stdout.decode()

    if git('rev-parse',revision).strip() != revision or git('merge-base',revision,BASE).strip() != BASE:
        raise ValueError('not the requested Base descendant')
    git('read-tree',THREE)
    diff = git('diff','--no-color','--no-ext-diff','--no-renames','-U1',BASE,revision)
    # Upstream has no slot runtime. Its two bank checks are inline instead of in create_bank().
    diff = diff.replace('     llama-moe-slot.cpp\n', '     llama-memory-hybrid.cpp\n')
    diff = diff.replace('moe_slot_bank_enabled() || arch !=', 'arch !=')
    diff = diff.replace('         if (moe_slot_bank_enabled()) {\n', '         // call the per-model loading function\n')
    diff,n = re.subn(r'^@@ .*?@@ ggml_tensor \* llama_moe_cache::create_bank[^\n]*\n(?:[ +\-].*\n)+',
                     '',diff,flags=re.M)
    if n != 1:
        raise RuntimeError('missing Base bank check')
    git('apply','--cached','--whitespace=error','-',data=diff.encode())
    path='src/llama-moe-cache.cpp'
    src = git('show',':'+path)
    if src.count('GGML_ASSERT(bank->nb[2] == t->nb[2]);') != 2:
        raise RuntimeError('unexpected bank code')
    src = src.replace('GGML_ASSERT(bank->nb[2] == t->nb[2]);','GGML_ASSERT(bank->nb[2] == llama_moe_projection_bytes(t));')
    blob = git('hash-object','-w','--stdin',data=src.encode()).strip()
    git('update-index','--cacheinfo','100644',blob,path)
    git('diff','--cached','--check',THREE)
    tree = git('write-tree').strip()
    print('tree',tree,flush=True)
    print(git('diff','--stat',THREE,tree))
    if expected and tree != expected:
        raise RuntimeError('build tree mismatch')
    (directory/'tree').write_text(tree+'\n')
    (directory/'revision').write_text(revision+'\n')
    (directory/'baseline').write_text(THREE+'\n')
    (directory/'product.diff').write_text(git('diff',THREE,tree))
    git('checkout-index','-a','--prefix='+str(directory/'src')+'/')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('repo',type=Path)
    parser.add_argument('revision')
    parser.add_argument('directory',type=Path)
    parser.add_argument('--expected')
    args=parser.parse_args()
    export(args.repo,args.revision,args.directory,args.expected)
