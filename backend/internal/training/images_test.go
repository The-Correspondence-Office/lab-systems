package training

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"hash/crc32"
	"image"
	"image/jpeg"
	"testing"

	"labd/internal/testmedia"
)

func TestImageFormatsAndAnimationRejection(t *testing.T) {
	s := newStore(t)
	d, _ := s.Create("formats", 0)
	var jpg bytes.Buffer
	if err := jpeg.Encode(&jpg, image.NewRGBA(image.Rect(0, 0, 16, 8)), nil); err != nil {
		t.Fatal(err)
	}
	if _, err := s.AddImage(context.Background(), d.ID, "photo.jpg", bytes.NewReader(jpg.Bytes())); err != nil {
		t.Fatal(err)
	}
	if _, err := s.AddImage(context.Background(), d.ID, "two.jpg", bytes.NewReader(append(jpg.Bytes(), jpg.Bytes()...))); err == nil {
		t.Fatal("accepted concatenated JPEGs")
	}
	// A valid APNG animation-control chunk, inserted after the IHDR.
	raw := imageBytes(t)
	chunk := make([]byte, 20)
	binary.BigEndian.PutUint32(chunk, 8)
	copy(chunk[4:], "acTL")
	binary.BigEndian.PutUint32(chunk[8:], 2)
	binary.BigEndian.PutUint32(chunk[16:], crc32.ChecksumIEEE(chunk[4:16]))
	apng := append(append(append([]byte{}, raw[:33]...), chunk...), raw[33:]...)
	if _, err := s.AddImage(context.Background(), d.ID, "animated.png", bytes.NewReader(apng)); err == nil {
		t.Fatal("accepted animated PNG")
	}
	testmedia.Need(t)
	data, _ := base64.StdEncoding.DecodeString("UklGRiIAAABXRUJQVlA4IBYAAAAwAQCdASoBAAEADsD+JaQAA3AAAAAA")
	if _, err := s.AddImage(context.Background(), d.ID, "still.webp", bytes.NewReader(data)); err != nil {
		t.Fatal(err)
	}
	duplicated := append(append([]byte{}, data...), data[12:]...)
	binary.LittleEndian.PutUint32(duplicated[4:], uint32(len(duplicated)-8))
	if _, err := s.AddImage(context.Background(), d.ID, "two.webp", bytes.NewReader(duplicated)); err == nil {
		t.Fatal("accepted multiple WebP image payloads")
	}
	// Setting the animation flag must not be accepted even without frame chunks.
	animated := []byte("RIFF\x00\x00\x00\x00WEBPVP8X\x0a\x00\x00\x00\x02\x00\x00\x00\x00\x00\x00\x00\x00\x00")
	binary.LittleEndian.PutUint32(animated[4:], uint32(len(animated)-8))
	if _, err := s.AddImage(context.Background(), d.ID, "animated.webp", bytes.NewReader(animated)); err == nil {
		t.Fatal("accepted animated WebP")
	}
}
