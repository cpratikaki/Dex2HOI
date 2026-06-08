import os
import glob

import wandb


class TrainPlatform:
    def __init__(self, save_dir, *args, **kwargs):
        self.path, file = os.path.split(save_dir)
        self.name = kwargs.get("name", file)

    def report_scalar(self, name, value, iteration, group_name=None):
        pass

    def report_media(self, title, series, iteration, local_path):
        pass

    def report_args(self, args, name):
        pass

    def close(self):
        pass


class ClearmlPlatform(TrainPlatform):
    def __init__(self, save_dir):
        from clearml import Task

        path, name = os.path.split(save_dir)
        self.task = Task.init(project_name="RL", task_name=name)
        self.logger = self.task.get_logger()

    def report_scalar(self, name, value, iteration, group_name):
        self.logger.report_scalar(
            title=group_name, series=name, iteration=iteration, value=value
        )

    def report_media(self, title, series, iteration, local_path):
        self.logger.report_media(
            title=title, series=series, iteration=iteration, local_path=local_path
        )

    def report_args(self, args, name):
        self.task.connect(args, name=name)

    def close(self):
        self.task.close()


class TensorboardPlatform(TrainPlatform):
    def __init__(self, save_dir, *args, **kwargs):
        super().__init__(save_dir, *args, **kwargs)
        from torch.utils.tensorboard import SummaryWriter
        import json

        self.writer = SummaryWriter(log_dir=save_dir)
        self.save_dir = save_dir

    def report_scalar(self, name, value, iteration, group_name=None):
        tag = f"{group_name}/{name}" if group_name else name
        self.writer.add_scalar(tag, value, iteration)

    def report_args(self, args, name):
        """Log hyperparameters as text."""
        import json
        if isinstance(args, dict):
            args_str = json.dumps(args, indent=2, default=str)
        else:
            args_str = str(args)
        self.writer.add_text(name, f"```\n{args_str}\n```", 0)

    def report_media(self, title, series, iteration, local_path):
        """Log videos to tensorboard."""
        import torch
        video_files = glob.glob(f"{local_path}/*.mp4")
        for i, video_file in enumerate(video_files[:5]):  # Limit to 5 videos
            try:
                import cv2
                cap = cv2.VideoCapture(video_file)
                frames = []
                while cap.isOpened() and len(frames) < 100:  # Limit frames
                    ret, frame = cap.read()
                    if not ret:
                        break
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frames.append(frame)
                cap.release()
                if frames:
                    # Convert to tensor: (N, T, C, H, W)
                    video_tensor = torch.tensor(frames).permute(0, 3, 1, 2).unsqueeze(0)
                    self.writer.add_video(f"{title}/{series}_{i}", video_tensor, iteration, fps=20)
            except Exception as e:
                print(f"Failed to log video {video_file}: {e}")

    def close(self):
        self.writer.close()


class NoPlatform(TrainPlatform):
    def __init__(self, save_dir, *args, **kwargs):
        pass


class WandBPlatform(TrainPlatform):
    import wandb

    wandb.require("core")


    def __init__(self, save_dir, config=None, *args, **kwargs):
        super().__init__(save_dir, *args, **kwargs)
        # Only login if not already authenticated
        if not self.wandb.api.api_key:
            api_key = os.getenv("WANDB_API_KEY")
            if api_key:
                self.wandb.login(key=api_key)
            else:
                self.wandb.login()  # Will use cached credentials or prompt

        self.wandb.init(
            project=kwargs.get("project", "amass_smplrifke"),
            name=self.name,
            id=self.name,  # in order to send continued runs to the same record
            resume="allow",  # in order to send continued runs to the same record
            save_code=True,
            config=config,
        )  # config can also be sent via report_args()

    def report_scalar(self, name, value, iteration, group_name=None):
        self.wandb.log({name: value}, step=iteration)

    def report_media(self, title, series, iteration, local_path):
        files = glob.glob(f"{local_path}/*.mp4")
        self.wandb.log(
            {series: [self.wandb.Video(file, format="mp4", fps=20) for file in files]},
            step=iteration,
        )

    def report_args(self, args, name, allow_val_change=True):
        self.wandb.config.update(
            args, allow_val_change=allow_val_change
        )  # allow_val_change=True allows overwriting config when resuming runs

    def watch_model(self, *args, **kwargs):
        self.wandb.watch(args, kwargs)

    def close(self):
        self.wandb.finish()
