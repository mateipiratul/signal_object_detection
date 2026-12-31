import torch
import json
import os
from sklearn.metrics import confusion_matrix, classification_report
from utils import read_rw

class ModelTrainer:
    def __init__(self, model, train_loader, val_loader, criterion, optimizer, scheduler=None, device_type="cuda"):
        self.device = torch.device(device_type if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.metrics_history = {}

    def step_scheduler(self, valid_acc):
        if self.scheduler is None:
            return

        if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            self.scheduler.step(valid_acc)
        else:
            self.scheduler.step()

    def load_checkpoint(self, cp_model):
        if not os.path.isfile(read_rw(f'models/{cp_model}/checkpoint_{cp_model}.pth')):
            print("no checkpoint found, starting training from scratch...")
            if os.path.isfile(read_rw(f'models/{cp_model}/{cp_model}_metrics.json')):
                os.remove(read_rw(f'models/{cp_model}/{cp_model}_metrics.json'))
            return 0, 0.0

        checkpoint = torch.load(read_rw(f'models/{cp_model}/checkpoint_{cp_model}.pth'))

        json_path = read_rw(f'models/{cp_model}/{cp_model}_metrics.json')
        if os.path.isfile(json_path):
            with open(json_path, 'r') as f:
                self.metrics_history = json.load(f)
        else:
            self.metrics_history = {}

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if self.scheduler:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        return checkpoint['epoch'] + 1, checkpoint['best_val_acc']

    def train_epoch(self):
        self.model.train()
        running_loss = 0.0
        correct, total = 0, 0

        for images, labels in self.train_loader:
            images, labels = images.to(self.device), labels.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(images)

            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()

            running_loss += loss.item()
        return running_loss / len(self.train_loader), correct / total

    def validate_epoch(self):
        self.model.eval()
        running_loss = 0.0
        correct, total = 0, 0

        with torch.no_grad():
            np_labels, np_predicted = [], []
            for images, labels in self.val_loader:
                images, labels = images.to(self.device), labels.to(self.device)

                outputs = self.model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

                loss = self.criterion(outputs, labels)
                running_loss += loss.item()

                np_labels.extend(labels.cpu().numpy())
                np_predicted.extend(predicted.cpu().numpy())

        return (correct / total, confusion_matrix(np_labels, np_predicted).tolist(),
                classification_report(np_labels, np_predicted, output_dict=True, zero_division=0),
                running_loss / len(self.val_loader))

    def fit(self, epochs, model_name='model'):
        start_epoch, best_val_acc = self.load_checkpoint(model_name)
        print(f"starting training from epoch {start_epoch}")

        for epoch in range(start_epoch, epochs):
            train_loss, train_acc = self.train_epoch()
            valid_acc, confs_mat, class_rep, valid_loss = self.validate_epoch()

            self.step_scheduler(valid_acc)

            print(f"epoch {epoch + 1}/{epochs} | train loss: {train_loss:.4f} | valid loss: {valid_loss:.4f} | train acc.: {train_acc:.4f} | val. acc.: {valid_acc:.4f}")

            checkpoint = {
                'epoch': epoch,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
                'best_val_acc': max(best_val_acc, valid_acc)
            }
            torch.save(checkpoint, read_rw(f'models/{model_name}/checkpoint_{model_name}.pth'))

            if valid_acc > best_val_acc:
                best_val_acc = valid_acc
                torch.save(checkpoint['model_state_dict'], read_rw(f'models/{model_name}/{model_name}.pth'))
                print(f"    | new best model saved at 'models/{model_name}/{model_name}.pth'")

            self.metrics_history[f'epoch_{epoch}'] = {
                'train_loss': train_loss,
                'val_acc': valid_acc,
                'confusion_matrix': confs_mat,
                'classification_report': class_rep,
                'learning_rate': self.optimizer.param_groups[0]['lr'],
                'train_acc': train_acc,
                'val_loss': valid_loss
            }

            with open(read_rw(f'models/{model_name}/{model_name}_metrics.json'), 'w') as f:
                json.dump(self.metrics_history, f, indent=4)

        return best_val_acc

class ModelTrainerRem:
    def __init__(self, model, train_loader, val_loader, criterion, optimizer, scheduler=None, device_type="cuda"):
        self.device = torch.device(device_type if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.metrics_history = {}

    def step_scheduler(self, valid_acc):
        if self.scheduler is None:
            return
        if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            self.scheduler.step(valid_acc)
        else:
            self.scheduler.step()

    def load_checkpoint(self, cp_model):
        checkpoint_path = read_rw(f'models/{cp_model}/checkpoint_{cp_model}.pth')
        json_path = read_rw(f'models/{cp_model}/{cp_model}_metrics.json')

        if not os.path.isfile(checkpoint_path):
            print("no checkpoint found, start training from scratch")
            if os.path.isfile(json_path):
                os.remove(json_path)
            return 0, 0.0

        print(f"resuming training from checkpoint {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        if os.path.isfile(json_path):
            with open(json_path, 'r') as f:
                self.metrics_history = json.load(f)
        else:
            self.metrics_history = {}

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if self.scheduler and 'scheduler_state_dict' in checkpoint and checkpoint['scheduler_state_dict']:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        return checkpoint['epoch'] + 1, checkpoint['best_val_acc']

    def train_epoch(self):
        self.model.train()
        running_loss = 0.0
        correct, total = 0, 0

        for images, labels in self.train_loader:
            images, labels = images.to(self.device), labels.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(images)

            _, predicted = torch.max(outputs.data, 1)
            _, true_dominant_labels = torch.max(labels.data, 1)

            total += labels.size(0)
            correct += (predicted == true_dominant_labels).sum().item()

            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()

            running_loss += loss.item()

        return running_loss / len(self.train_loader), correct / total

    def validate_epoch(self):
        self.model.eval()
        running_loss = 0.0
        correct, total = 0, 0

        with torch.no_grad():
            np_labels, np_predicted = [], []
            for images, labels in self.val_loader:
                images, labels = images.to(self.device), labels.to(self.device)

                outputs = self.model(images)
                _, predicted = torch.max(outputs.data, 1)
                _, true_dominant_labels = torch.max(labels.data, 1)

                total += labels.size(0)
                correct += (predicted == true_dominant_labels).sum().item()

                loss = self.criterion(outputs, labels)
                running_loss += loss.item()

                np_labels.extend(true_dominant_labels.cpu().numpy())
                np_predicted.extend(predicted.cpu().numpy())

        return (correct / total, confusion_matrix(np_labels, np_predicted).tolist(),
                classification_report(np_labels, np_predicted, output_dict=True, zero_division=0),
                running_loss / len(self.val_loader))

    def fit(self, epochs, model_name='model'):
        start_epoch, best_val_acc = self.load_checkpoint(model_name)
        print(f"start train from epoch {start_epoch}")

        for epoch in range(start_epoch, epochs):
            train_loss, train_acc = self.train_epoch()
            valid_acc, confs_mat, class_rep, valid_loss = self.validate_epoch()

            self.step_scheduler(valid_acc)

            print(f"ep {epoch + 1}/{epochs} | train loss: {train_loss:.4f} | valid oss: {valid_loss:.4f} | train acc.: {train_acc:.4f} | val acc.: {valid_acc:.4f}")

            checkpoint = {
                'epoch': epoch,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
                'best_val_acc': max(best_val_acc, valid_acc)
            }
            torch.save(checkpoint, read_rw(f'models/{model_name}/checkpoint_{model_name}.pth'))

            if valid_acc > best_val_acc:
                best_val_acc = valid_acc
                torch.save(checkpoint['model_state_dict'], read_rw(f'models/{model_name}/{model_name}.pth'))
                print(f"   | best model saved at 'models/{model_name}/{model_name}.pth'")

            # needed for plotting out the results
            self.metrics_history[f'epoch_{epoch}'] = {
                'train_loss': train_loss,
                'val_acc': valid_acc,
                'confusion_matrix': confs_mat,
                'classification_report': class_rep,
                'learning_rate': self.optimizer.param_groups[0]['lr'],
                'train_acc': train_acc,
                'val_loss': valid_loss
            }

            with open(read_rw(f'models/{model_name}/{model_name}_metrics.json'), 'w') as f:
                json.dump(self.metrics_history, f, indent=4)

        return best_val_acc
