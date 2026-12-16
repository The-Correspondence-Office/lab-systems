# Speech

In Create, select Speech and a model. Enter the words to speak. Use a clean recording of one speaker for a reference (up to 30 seconds). See the [API examples](../../backend/internal/api/docs/api.md#speech-from-text) and each model's guide.

On the test host, run these commands from the repository root:

```sh
deploy/build-worker.sh speech
for model in voxcpm irodori omnivoice vibevoice vibevoice7b; do
  workers/$model/download.sh /srv/ssd/lab/speech/$model
  deploy/build-worker.sh "$model"
done
```

The five workers share the base image. Each loads one model on the first job and keeps it until Lab stops the container. The model folders are read-only during inference.
