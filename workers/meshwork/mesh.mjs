import {readFile, writeFile} from 'node:fs/promises';
import {Logger, NodeIO} from '@gltf-transform/core';
import {ALL_EXTENSIONS} from '@gltf-transform/extensions';
import {simplifyPrimitive, weldPrimitive} from '@gltf-transform/functions';
import sharp from 'sharp';
import {MeshoptSimplifier} from 'meshoptimizer';

const io = new NodeIO().registerExtensions(ALL_EXTENSIONS)
    .setLogger(new Logger(Logger.Verbosity.SILENT));

function flat(attr, a, b, c, points) {
    const [p, q, r] = points;
    attr.getElement(a, p);
    attr.getElement(b, q);
    attr.getElement(c, r);
    const x = q[0]-p[0], y = q[1]-p[1], z = q[2]-p[2];
    const u = r[0]-p[0], v = r[1]-p[1], w = r[2]-p[2];
    return x*v === y*u && (attr.getType() === 'VEC2' || (x*w === z*u && y*w === z*v));
}

function inspect(root, bytes) {
    const stats = {bytes, meshes: root.listMeshes().length, materials: root.listMaterials().length,
        textures: root.listTextures().length, primitives: 0, vertices: 0, triangles: 0,
        degenerate_triangles: 0, boundary_edges: 0, non_manifold_edges: 0,
        missing_normal_vertices: 0, missing_uv_vertices: 0, tiled_uv_vertices: 0,
        degenerate_uv_triangles: 0};
    for (const mesh of root.listMeshes()) for (const prim of mesh.listPrimitives()) {
        const pos = prim.getAttribute('POSITION'), uv = prim.getAttribute('TEXCOORD_0');
        const n = pos?.getCount(), indices = prim.getIndices()?.getArray();
        const count = indices?.length ?? n;
        if (prim.getMode() !== 4 || !n || !count || count % 3 || pos.getType() !== 'VEC3')
            throw Error('Expected a GLB with triangle lists and positions');
        if (prim.listAttributes().some(a => a.getCount() !== n) || (uv && uv.getType() !== 'VEC2'))
            throw Error('Invalid vertex attributes');
        stats.primitives++;
        stats.vertices += n;
        stats.triangles += count / 3;
        if (!prim.getAttribute('NORMAL')) stats.missing_normal_vertices += n;
        if (!uv) stats.missing_uv_vertices += n;
        const point = [], tex = [];
        for (let i = 0; i < n; i++) {
            if (!pos.getElement(i, point).every(Number.isFinite)) throw Error('Invalid position');
            if (!uv) continue;
            if (!uv.getElement(i, tex).every(Number.isFinite)) throw Error('Invalid UV');
            if (tex.some(v => v < 0 || v > 1)) stats.tiled_uv_vertices++;
        }
        // Index topology per primitive: UV seams can appear as open edges.
        const edges = new Map();
        function edge(a, b) {
            const key = Math.min(a,b)*n + Math.max(a,b);
            edges.set(key, (edges.get(key) ?? 0) + 1);
        }
        const xyz = [[], [], []], st = [[], [], []];
        for (let i = 0; i < count; i += 3) {
            const a = indices?.[i] ?? i, b = indices?.[i+1] ?? i+1, c = indices?.[i+2] ?? i+2;
            if (Math.max(a,b,c) >= n || Math.min(a,b,c) < 0) throw Error('Index outside vertex array');
            if (flat(pos, a,b,c, xyz)) stats.degenerate_triangles++;
            if (uv && flat(uv, a,b,c, st)) stats.degenerate_uv_triangles++;
            edge(a,b); edge(b,c); edge(c,a);
        }
        for (const uses of edges.values()) {
            if (uses === 1) stats.boundary_edges++;
            if (uses > 2) stats.non_manifold_edges++;
        }
    }
    if (!stats.triangles) throw Error('No triangles in GLB');
    return stats;
}

function selectMaterials(doc, index, texture = false) {
    const root = doc.getRoot(), materials = root.listMaterials();
    if (index >= materials.length) throw Error('Material index out of range');
    const selected = index === -1 ? materials : [materials[index]];
    let fallback;
    for (const mesh of root.listMeshes()) for (const prim of mesh.listPrimitives()) {
        if (index !== -1 && prim.getMaterial() !== materials[index]) continue;
        if (texture && !prim.getAttribute('TEXCOORD_0')) throw Error('Selected primitive needs TEXCOORD_0');
        if (!prim.getMaterial()) {
            if (!fallback) {
                fallback = doc.createMaterial();
                if (texture) fallback.setMetallicFactor(0);
                selected.push(fallback);
            }
            prim.setMaterial(fallback);
        }
    }
    return selected;
}

async function loadMap(doc, name, path) {
    const image = sharp(await readFile(path), {ignoreIcc: name !== 'basecolor'});
    const {format, width, height} = await image.metadata();
    if (!['png', 'jpeg', 'webp'].includes(format)) throw Error(`Unsupported ${name} image`);
    let png;
    if (name === 'roughness') {
        // glTF reads roughness from G and metallic from B. AO has its own R texture.
        const pixels = await image.removeAlpha().raw().toBuffer();
        for (let i = 0; i < pixels.length; i += 3) {
            pixels[i+1] = pixels[i];
            pixels[i] = 255;
            pixels[i+2] = 0;
        }
        png = await sharp(pixels, {raw: {width, height, channels: 3}}).png().toBuffer();
    } else {
        png = await image.png().toBuffer();
    }
    return doc.createTexture(name).setImage(png).setMimeType('image/png');
}

async function applyMaps(doc, p) {
    const materials = selectMaterials(doc, p.material_index, true);
    const maps = {}, replaced = new Set();
    for (const [name, path] of Object.entries(p.maps)) maps[name] = await loadMap(doc, name, path);
    for (const mat of materials) {
        for (const [slot, map] of [['BaseColor', maps.basecolor], ['Normal', maps.normal],
                ['MetallicRoughness', maps.roughness], ['Occlusion', maps.ao]]) {
            if (!map) continue;
            replaced.add(mat[`get${slot}Texture`]());
            mat[`set${slot}Texture`](map);
            mat[`get${slot}TextureInfo`]().setTexCoord(0).setExtension('KHR_texture_transform', null);
        }
        mat.setExtension('KHR_materials_unlit', null);
        mat.setBaseColorFactor([1, 1, 1, 1]);
        if (maps.normal) mat.setNormalScale(1);
        if (maps.ao) mat.setOcclusionStrength(1);
        if (maps.roughness) mat.setRoughnessFactor(1).setMetallicFactor(0);
    }
    for (const old of replaced) {
        if (old && old.listParents().every(parent => parent === doc.getRoot())) old.dispose();
    }
}

function editMaterials(doc, p) {
    const materials = selectMaterials(doc, p.material_index);
    if (p.roughness < 0 && p.metallic < 0 && p.sides === 'keep') return false;
    materials.forEach(mat => {
        if (p.roughness >= 0) mat.setRoughnessFactor(p.roughness);
        if (p.metallic >= 0) mat.setMetallicFactor(p.metallic);
        if (p.sides !== 'keep') mat.setDoubleSided(p.sides === 'double');
    });
    return true;
}

async function reduce(root, ratio, p) {
    await MeshoptSimplifier.ready;
    for (const mesh of root.listMeshes()) for (const prim of mesh.listPrimitives()) {
        if (!prim.getIndices()) weldPrimitive(prim);
        const count = prim.getIndices().getCount();
        if (count <= 3) continue;
        simplifyPrimitive(prim, {simplifier: MeshoptSimplifier, ratio: Math.max(3/count, ratio),
            error: p.error, lockBorder: p.lock_border});
        if (!prim.getIndices().getCount()) throw Error('Empty primitive after reduction. Increase ratio.');
    }
}

async function run(input, output, kind, p) {
    const bytes = await readFile(input);
    if (bytes.readUInt32LE(8) !== bytes.length) throw Error('Invalid GLB length');
    // Binary API only: never resolve a path or URL from the model.
    let model;
    try {
        model = await io.binaryToJSON(bytes);
    } catch (err) {
        throw Error('Expected a GLB with embedded resources. ' + err.message);
    }
    for (const name of model.json.extensionsUsed ?? []) {
        if (kind === 'meshwork.texture' && name === 'KHR_materials_variants')
            throw Error('Choose a single material variant before applying textures');
        if (!ALL_EXTENSIONS.some(ext => ext.EXTENSION_NAME === name) || /compression|primitive_restart/.test(name))
            throw Error(`Unsupported extension: ${name}`);
    }
    const doc = await io.readJSON(model), root = doc.getRoot();
    const source = inspect(root, bytes.length);
    let result = bytes;
    if (kind === 'meshwork.texture') {
        await applyMaps(doc, p);
        result = await io.writeBinary(doc);
    } else if (kind === 'meshwork.material') {
        if (editMaterials(doc, p)) result = await io.writeBinary(doc);
    } else if (kind === 'meshwork.reduce' || kind === 'meshwork.lod') {
        const ratio = p.target_faces ? p.target_faces / source.triangles : p.ratio ** p.level;
        if (ratio < 1) {
            await reduce(root, ratio, p);
            result = await io.writeBinary(doc);
        }
    }
    const stats = result === bytes ? source : inspect(root, result.length);
    await writeFile(output, result);
    console.log(JSON.stringify({source, output: stats}));
}

const [input, output, kind, params] = process.argv.slice(2);
run(input, output, kind, JSON.parse(params)).catch(err => {
    console.error(err.message);
    process.exitCode = 1;
});
