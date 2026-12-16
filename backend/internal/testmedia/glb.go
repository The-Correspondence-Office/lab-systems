package testmedia

import "encoding/binary"

const Triangle = `{"asset":{"version":"2.0"},"buffers":[{"byteLength":36}],"bufferViews":[{"buffer":0,"byteLength":36}],"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}],"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}]}`

// GLB packs metadata and a triangle followed by optional embedded image data.
func GLB(doc string, image []byte) []byte {
	for len(doc)%4 != 0 {
		doc += " "
	}
	bin := make([]byte, 36)
	bin[14], bin[15], bin[30], bin[31] = 128, 63, 128, 63
	bin = append(bin, image...)
	for len(bin)%4 != 0 {
		bin = append(bin, 0)
	}
	data := []byte("glTF")
	word := func(n int) { data = binary.LittleEndian.AppendUint32(data, uint32(n)) }
	word(2)
	word(28 + len(doc) + len(bin))
	word(len(doc))
	data = append(data, "JSON"...)
	data = append(data, doc...)
	word(len(bin))
	data = append(data, "BIN\x00"...)
	return append(data, bin...)
}
