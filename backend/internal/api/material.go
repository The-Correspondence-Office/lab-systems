package api

import (
	"archive/zip"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"

	"labd/internal/store"
)

func (s *Server) materialZip(w http.ResponseWriter, r *http.Request) {
	item, ok := s.itemFor(w, r)
	if !ok {
		return
	}
	if item.Kind != "tatami.material" || item.JobID == nil {
		writeError(w, http.StatusNotFound, "not a material")
		return
	}
	// Open the complete set before sending headers. A map can be deleted independently.
	names := [...]string{"basecolor.png", "normal.png", "height.png", "roughness.png", "ao.png"}
	var files [len(names)]*os.File
	for i := range names {
		m, err := s.lib.Store.Output(r.Context(), *item.JobID, i)
		if err == nil && m.Owner == item.Owner && m.MIME == "image/png" {
			files[i], err = os.Open(s.lib.MediaPath(m))
		}
		if err != nil && !errors.Is(err, store.ErrNotFound) && !errors.Is(err, os.ErrNotExist) {
			fail(w, err)
			return
		}
		if files[i] == nil {
			writeError(w, http.StatusNotFound, "material map missing")
			return
		}
		defer files[i].Close()
	}
	w.Header().Set("Content-Type", "application/zip")
	w.Header().Set("Content-Disposition", fmt.Sprintf(`attachment; filename="material-%d.zip"`, *item.JobID))
	z := zip.NewWriter(w)
	for i, f := range files {
		dst, err := z.CreateHeader(&zip.FileHeader{Name: names[i], Method: zip.Store})
		if err != nil {
			return
		}
		if _, err := io.Copy(dst, f); err != nil {
			return
		}
	}
	z.Close()
}
