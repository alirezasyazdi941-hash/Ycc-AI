import { CognitiveOrchestrator } from './core/cognitiveOrchestrator.ts';
import { AppView } from './ui/appView.ts';
import { AmbientCognitiveScene } from './visual/ambientScene.ts';

declare global {
  interface Window {
    __NONONICK_YCCA_HOST__?: {
      ask: (question: string, onToken?: (tok: string) => void) => ReturnType<CognitiveOrchestrator['ask']>;
      submitFeedback: CognitiveOrchestrator['submitFeedback'];
    };
  }
}

async function bootstrap(): Promise<void> {
  const bgMount = document.getElementById('app-bg');
  const root = document.getElementById('root');
  if (!root) return;

  let ambient: AmbientCognitiveScene | null = null;
  if (bgMount) {
    ambient = new AmbientCognitiveScene(bgMount);
    ambient.init();
  }

  const orchestrator = new CognitiveOrchestrator();
  const appView = new AppView(root, orchestrator, ambient);

  // Expose host bridge so the standalone single-script floating widget can share the full 8-module core
  window.__NONONICK_YCCA_HOST__ = {
    ask: (question, onToken) => {
      ambient?.pulseActivity(1.0);
      return orchestrator.ask(question, { onToken });
    },
    submitFeedback: (experienceId, feedback, correctedAnswer) =>
      orchestrator.submitFeedback(experienceId, feedback, correctedAnswer),
  };

  await appView.init();
}

document.addEventListener('DOMContentLoaded', () => {
  void bootstrap();
});
