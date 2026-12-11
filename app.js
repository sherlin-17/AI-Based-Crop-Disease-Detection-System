import { createNavbar } from './components/Navbar.js';
import { createFooter } from './components/Footer.js';
import { createChatbotWidget } from './components/ChatbotWidget.js';
import { renderHomePage } from './pages/Home.js';
import { renderDetectionPage } from './pages/Detection.js';
import { renderHowItWorksPage } from './pages/HowItWorks.js';
import { renderAboutPage } from './pages/About.js';

class App {
  constructor() {
    this.appEl = document.getElementById('app');
    this.currentPage = 'home';
    this.init();
  }

  init() {
    this.render();
  }

  navigate(pageId) {
    this.currentPage = pageId;
    this.render();
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }

  render() {
    this.appEl.innerHTML = '';

    // Create Navigation Bar with Language Callback
    const navbar = createNavbar(
      (page) => this.navigate(page),
      () => this.render()
    );
    this.appEl.appendChild(navbar);

    // Main Content Wrapper
    const main = document.createElement('main');

    switch (this.currentPage) {
      case 'home':
        main.appendChild(renderHomePage((page) => this.navigate(page)));
        break;
      case 'detection':
        main.appendChild(renderDetectionPage());
        break;
      case 'how-it-works':
        main.appendChild(renderHowItWorksPage());
        break;
      case 'crops':
        main.appendChild(renderHomePage((page) => this.navigate(page)));
        setTimeout(() => {
          const el = document.querySelector('.crops-section');
          if (el) el.scrollIntoView({ behavior: 'smooth' });
        }, 100);
        break;
      case 'about':
        main.appendChild(renderAboutPage());
        break;
      case 'contact':
        main.appendChild(renderAboutPage());
        setTimeout(() => {
          const el = document.querySelector('#contact');
          if (el) el.scrollIntoView({ behavior: 'smooth' });
        }, 100);
        break;
      default:
        main.appendChild(renderHomePage((page) => this.navigate(page)));
    }

    this.appEl.appendChild(main);

    // Create Footer
    const footer = createFooter((page) => this.navigate(page));
    this.appEl.appendChild(footer);

    // Mount Floating Chatbot Assistant
    const chatbot = createChatbotWidget();
    this.appEl.appendChild(chatbot);
  }
}

// Initialize Application when DOM ready
document.addEventListener('DOMContentLoaded', () => {
  new App();
});
