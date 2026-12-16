"""Read a self-contained GLB and append tracks without re-encoding the mesh."""
import json
import struct


def read(path, rigged=False, metadata_only=False):
    with path.open('rb') as f:
        try:
            magic, version, size, length, kind = struct.unpack('<4sIII4s', f.read(20))
            if (magic, version, size, kind) != (b'glTF', 2, path.stat().st_size, b'JSON') or length > 16 << 20:
                raise ValueError('Expected GLB 2.0 with a JSON chunk up to 16 MiB')
            doc = json.loads(f.read(length))
            n, kind = struct.unpack('<I4s', f.read(8))
            if kind != b'BIN\0' or f.tell() + n != size or not doc['meshes']:
                raise ValueError('Expected a binary GLB mesh')
            buffers = doc['buffers']
            if (len(buffers) != 1 or not 0 <= n - buffers[0]['byteLength'] <= 3 or
                    any('uri' in item for item in buffers + doc.get('images', []))):
                raise ValueError('All buffers and textures must be embedded')
            if rigged:
                if len(doc.get('skins', [])) != 1 or len(doc['skins'][0]['joints']) < 2:
                    raise ValueError('Expected one skin with at least two joints')
                meshes = [node for node in doc['nodes'] if 'mesh' in node]
                if not meshes or any(node.get('skin') != 0 for node in meshes):
                    raise ValueError('Unbound mesh in rig')
                for mesh in doc['meshes']:
                    for p in mesh['primitives']:
                        if not {'POSITION', 'JOINTS_0', 'WEIGHTS_0'} <= p['attributes'].keys():
                            raise ValueError('Missing skin weights or joint indices')
            elif doc.get('skins') or doc.get('animations'):
                raise ValueError('Expected a static mesh without a rig')
            return doc, None if metadata_only else bytearray(f.read(n))
        except (struct.error, KeyError, TypeError, AttributeError, IndexError) as exc:
            raise ValueError('Malformed GLB') from exc


def write(path, doc, data):
    doc['buffers'][0]['byteLength'] = len(data)
    text = json.dumps(doc, separators=(',', ':'), allow_nan=False).encode()
    text += b' ' * (-len(text) % 4)
    with path.open('wb') as f:
        f.write(struct.pack('<4sIII4s', b'glTF', 2, 28 + len(text) + len(data), len(text), b'JSON'))
        f.write(text)
        f.write(struct.pack('<I4s', len(data), b'BIN\0'))
        f.write(data)
