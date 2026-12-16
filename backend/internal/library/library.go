// Package library keeps the media files and their database rows in step.
package library

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"

	"labd/internal/media"
	"labd/internal/store"
	"labd/internal/training"
)

var ErrNoThumb = errors.New("this item has no thumbnail")

// Library is the data folder: lab.sqlite3, media/, thumbs/, work/ and tmp/.
type Library struct {
	Dir      string
	Store    *store.Store
	Training *training.Store
}

func Open(dir string) (*Library, error) {
	dir, err := filepath.Abs(dir) // the work folder is mounted into containers by path
	if err != nil {
		return nil, err
	}
	for _, sub := range []string{"media", "thumbs", "work", "tmp"} {
		if err := os.MkdirAll(filepath.Join(dir, sub), 0o755); err != nil {
			return nil, err
		}
	}
	s, err := store.Open(filepath.Join(dir, "lab.sqlite3"))
	if err != nil {
		return nil, err
	}
	t, err := training.Open(filepath.Join(dir, "training"))
	if err != nil {
		s.Close()
		return nil, err
	}
	return &Library{Dir: dir, Store: s, Training: t}, nil
}

func (l *Library) Close() error { return errors.Join(l.Training.Close(), l.Store.Close()) }

func (l *Library) MediaPath(item store.Item) string { return filepath.Join(l.Dir, "media", item.File) }

func (l *Library) scaledPath(id int64, edge int) string {
	return filepath.Join(l.Dir, "thumbs", fmt.Sprintf("%d-%d.jpg", id, edge))
}

// TempFile creates a file in the data folder, so a later Import is a rename on the same disk.
func (l *Library) TempFile() (*os.File, error) {
	return os.CreateTemp(filepath.Join(l.Dir, "tmp"), "upload-*")
}

// Import probes src, moves it into the media folder and records it as an item.
// meta gives the origin, and for job results the job id and output index.
// src is gone afterwards, unless the import failed before the move.
func (l *Library) Import(ctx context.Context, src string, meta store.Item) (store.Item, error) {
	var info media.Info
	var err error
	if meta.Origin == store.OriginJob && meta.Media == string(media.Scene) {
		info, err = media.ProbeScene(src, meta.Kind)
	} else {
		info, err = media.Probe(ctx, src)
	}
	if err != nil {
		return store.Item{}, err
	}
	stat, err := os.Stat(src)
	if err != nil {
		return store.Item{}, err
	}
	name := randomName() + info.Ext
	dst := filepath.Join(l.Dir, "media", name)
	if err := moveFile(src, dst); err != nil {
		return store.Item{}, err
	}
	meta.Media, meta.MIME, meta.File, meta.Size = string(info.Media), info.MIME, name, stat.Size()
	meta.Width, meta.Height, meta.Duration = info.Width, info.Height, info.Duration
	item, err := l.Store.AddItem(ctx, meta)
	if err != nil {
		os.Remove(dst)
		return store.Item{}, err
	}
	return item, nil
}

// Thumb returns the path of the item's thumbnail and creates it on first use.
func (l *Library) Thumb(ctx context.Context, item store.Item) (string, error) {
	return l.Scaled(ctx, item, media.ThumbEdge)
}

// Scaled returns a JPEG of the item (the first frame of a video) at most edge pixels wide or high.
func (l *Library) Scaled(ctx context.Context, item store.Item, edge int) (string, error) {
	if item.Media == string(media.Scene) || !media.Kind(item.Media).HasThumbnail() {
		return "", ErrNoThumb
	}
	path := l.scaledPath(item.ID, edge)
	return path, media.Scaled(ctx, l.MediaPath(item), path, edge)
}

// Delete removes an item and its files.
func (l *Library) Delete(ctx context.Context, id int64) (store.Item, error) {
	// The rows are gone after the first step, so the file cleanup must not be cancelled.
	item, err := l.Store.DeleteItem(context.WithoutCancel(ctx), id)
	if err != nil {
		return store.Item{}, err
	}
	l.removeFiles(item)
	return item, nil
}

// Prune deletes non-favorites up to an item id (see store.Prune) and returns how many it removed.
func (l *Library) Prune(ctx context.Context, owner, through int64) (int, error) {
	deleted, err := l.Store.Prune(context.WithoutCancel(ctx), owner, through)
	if err != nil {
		return 0, err
	}
	for _, item := range deleted {
		l.removeFiles(item)
	}
	return len(deleted), nil
}

func (l *Library) removeFiles(item store.Item) {
	os.Remove(l.MediaPath(item))
	scaled, _ := filepath.Glob(filepath.Join(l.Dir, "thumbs", strconv.FormatInt(item.ID, 10)+"-*.jpg"))
	for _, path := range scaled {
		os.Remove(path)
	}
}

func randomName() string {
	b := make([]byte, 16)
	rand.Read(b)
	return hex.EncodeToString(b)
}

// moveFile renames src to dst, or copies it when they are on different disks.
func moveFile(src, dst string) error {
	if err := os.Rename(src, dst); err == nil {
		return nil
	}
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	out, err := os.OpenFile(dst, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644)
	if err != nil {
		return err
	}
	if _, err := io.Copy(out, in); err != nil {
		out.Close()
		os.Remove(dst)
		return fmt.Errorf("copy %s: %w", src, err)
	}
	if err := out.Close(); err != nil {
		os.Remove(dst)
		return err
	}
	return os.Remove(src)
}
