import numbers
import os
import tempfile
import wandb

import util.logger as logger
import util.video as video


class WandbLogger(logger.Logger):
    MISC_TAG = "Misc"

    def __init__(self, project_name, param_config):
        super().__init__()
        
        self._project_name = project_name
        self._param_config = param_config
        self._step_var_key = None
        self._collections = dict()
        return
    
    def reset(self):
        super().reset()
        return

    def configure_output_file(self, filename=None):
        super().configure_output_file(filename)

        if (logger.Logger.is_root()):
            out_dir = os.path.dirname(os.path.abspath(filename))
            exp_name = os.environ.get("WANDB_NAME", os.path.basename(out_dir))
            project_name = os.environ.get("WANDB_PROJECT", self._project_name)
            entity = os.environ.get("WANDB_ENTITY")
            group = os.environ.get("WANDB_GROUP")
            mode = os.environ.get("WANDB_MODE")
            tags = [tag.strip() for tag in os.environ.get("WANDB_TAGS", "").split(",") if tag.strip()]
            wandb.init(project=project_name,
                       entity=entity,
                       name=exp_name,
                       group=group,
                       tags=tags,
                       mode=mode,
                       dir=out_dir,
                       config=self._param_config)
            wandb.define_metric("1_Info/Samples")
            wandb.define_metric("*", step_metric="1_Info/Samples")
            self._add_run_meta()
        
        return

    def _add_run_meta(self):
        # RUN_META_FILE (set by tsinghua's pipelines/lab_train.sbatch): a flat yaml {key: value} summary of the run
        # (tools/lab/run_meta.py) merged into the run config. Bookkeeping only: any error is printed and ignored.
        path = os.environ.get("RUN_META_FILE", "")
        if (path == "" or not os.path.isfile(path)):
            return
        try:
            import yaml
            with open(path) as f:
                meta = yaml.safe_load(f) or {}
            wandb.config.update(meta, allow_val_change=True)
            logger.Logger.print("Added {} run metadata keys to the W&B config from {}".format(len(meta), path))
        except Exception as e:
            logger.Logger.print("WARNING: run metadata not added to the W&B config ({})".format(e))
        return

    def log(self, key, val, collection=None, quiet=False):
        super().log(key, val, collection, quiet)

        if (collection is not None):
            self._add_collection(collection, key)
        return

    def write_log(self):
        row_count = self._row_count

        super().write_log()

        if (logger.Logger.is_root() and (wandb.run is not None)):
            if (row_count == 0):
                self._key_tags = self._build_key_tags()
            
            out_dict = dict()
            out_videos = dict()

            for i, key in enumerate(self.log_headers):
                entry = self.log_current_row.get(key, "")
                val = entry.val
                tag = self._key_tags[i]
                
                if (isinstance(val, video.Video)):
                    out_videos[tag] = val
                elif (isinstance(entry.val, numbers.Number)):
                    out_dict[tag] = val
                else:
                    assert(False), "Unsupported WandB value type: {}".format(type(val))

            step_val = self._get_step_val()
            wandb.log(out_dict, step=int(step_val))

            if (len(out_videos) > 0):
                self._write_videos(out_videos)
        return
    
    def _add_collection(self, name, key):
        if (name not in self._collections):
            self._collections[name] = []
        self._collections[name].append(key)
        return
    
    def _build_key_tags(self):
        tags = []
        for key in self.log_headers:
            curr_tag = WandbLogger.MISC_TAG
            for col_tag, col_keys in self._collections.items():
                if key in col_keys:
                    curr_tag = col_tag

            curr_tags = "{:s}/{:s}".format(curr_tag, key)
            tags.append(curr_tags)

        return tags
    
    def _get_step_val(self):
        step_val = self._row_count
        if (self._step_key is not None):
            step_val = self.log_current_row.get(self._step_key, "").val
        return step_val

    def _write_videos(self, video_dict):
        step_val = self._get_step_val()
        for key, video in video_dict.items():
            self._write_video(step_val, key, video)
        return

    def _write_video(self, step_val, key, video):
        num_frames = video.get_num_frames()
        if (num_frames > 0):
            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=True) as tmp:
                video.save(tmp.name)
                vid_name = os.path.basename(key)
                wandb.log({vid_name: wandb.Video(tmp.name, format="mp4")}, step=step_val)
        return

    def log_model(self, filename):
        if (logger.Logger.is_root() and wandb.run is not None and os.path.isfile(filename)):
            artifact = wandb.Artifact(name="{}-model".format(wandb.run.id), type="model")
            artifact.add_file(filename, name="model.pt")
            wandb.log_artifact(artifact, aliases=["final"])
        return

    def finish(self):
        if (logger.Logger.is_root() and wandb.run is not None):
            wandb.finish()
        return