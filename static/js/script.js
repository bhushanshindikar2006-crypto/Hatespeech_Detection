// ===== ADVANCED UI INTERACTIONS =====

class HateSpeechUI {
    constructor() {
        this.init();
    }
    
    init() {
        this.initLoader();
        this.initFileUpload();
        this.initAnimations();
        this.initTooltips();
        this.initModals();
        this.initCharts();
        this.initFormValidation();
        this.initKeyboardShortcuts();
        this.initTheme();
        this.initParticles();
    }
    
    // ===== LOADER =====
    initLoader() {
        this.loader = document.getElementById('globalLoader');
        
        // Show loader on form submit
        document.querySelectorAll('form').forEach(form => {
            form.addEventListener('submit', (e) => {
                if (form.checkValidity()) {
                    this.showLoader('Processing your request...');
                }
            });
        });
    }
    
    showLoader(message = 'Loading...') {
        if (this.loader) {
            this.loader.classList.add('active');
            const textEl = this.loader.querySelector('.loader-text');
            if (textEl) textEl.textContent = message;
        }
    }
    
    hideLoader() {
        if (this.loader) {
            this.loader.classList.remove('active');
        }
    }
    
    // ===== FILE UPLOAD =====
    initFileUpload() {
        const dropZone = document.getElementById('dropZone');
        const fileInput = document.getElementById('fileInput');
        
        if (!dropZone || !fileInput) return;
        
        // Prevent default drag behaviors
        ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
            dropZone.addEventListener(eventName, preventDefaults, false);
            document.body.addEventListener(eventName, preventDefaults, false);
        });
        
        function preventDefaults(e) {
            e.preventDefault();
            e.stopPropagation();
        }
        
        // Highlight drop zone on drag over
        ['dragenter', 'dragover'].forEach(eventName => {
            dropZone.addEventListener(eventName, () => {
                dropZone.classList.add('dragover');
            });
        });
        
        ['dragleave', 'drop'].forEach(eventName => {
            dropZone.addEventListener(eventName, () => {
                dropZone.classList.remove('dragover');
            });
        });
        
        // Handle dropped files
        dropZone.addEventListener('drop', (e) => {
            const files = e.dataTransfer.files;
            if (files.length) {
                fileInput.files = files;
                this.updateFileLabel(files[0].name);
                fileInput.dispatchEvent(new Event('change'));
            }
        });
        
        // Handle file selection
        fileInput.addEventListener('change', (e) => {
            if (e.target.files.length) {
                this.updateFileLabel(e.target.files[0].name);
            }
        });
        
        // Click to upload
        dropZone.addEventListener('click', () => fileInput.click());
    }
    
    updateFileLabel(filename) {
        const label = document.getElementById('fileLabel');
        if (label) {
            label.textContent = `📎 Selected: ${filename}`;
            label.style.animation = 'pulse 0.5s ease';
        }
    }
    
    // ===== ANIMATIONS =====
    initAnimations() {
        // Intersection Observer for scroll animations
        const observer = new IntersectionObserver((entries) => {
            entries.forEach(entry => {
                if (entry.isIntersecting) {
                    entry.target.classList.add('fade-in');
                    observer.unobserve(entry.target);
                }
            });
        }, { threshold: 0.1 });
        
        document.querySelectorAll('.animate-on-scroll').forEach(el => {
            observer.observe(el);
        });
        
        // Typing animation for headers
        this.initTypingAnimation();
    }
    
    initTypingAnimation() {
        const elements = document.querySelectorAll('[data-typing]');
        elements.forEach(el => {
            const text = el.textContent;
            el.textContent = '';
            let i = 0;
            
            const type = () => {
                if (i < text.length) {
                    el.textContent += text.charAt(i);
                    i++;
                    setTimeout(type, 50);
                }
            };
            
            type();
        });
    }
    
    // ===== TOOLTIPS =====
    initTooltips() {
        document.querySelectorAll('[data-tooltip]').forEach(el => {
            el.addEventListener('mouseenter', (e) => {
                const tooltip = e.target.getAttribute('data-tooltip');
                console.log('Tooltip:', tooltip); // For debugging
            });
        });
    }
    
    // ===== MODALS =====
    initModals() {
        document.querySelectorAll('[data-modal]').forEach(btn => {
            btn.addEventListener('click', () => {
                const modalId = btn.getAttribute('data-modal');
                this.openModal(modalId);
            });
        });
        
        document.querySelectorAll('.modal-close, .modal-overlay').forEach(el => {
            el.addEventListener('click', () => {
                this.closeAllModals();
            });
        });
    }
    
    openModal(modalId) {
        const modal = document.getElementById(modalId);
        if (modal) {
            modal.classList.add('active');
            document.body.style.overflow = 'hidden';
        }
    }
    
    closeAllModals() {
        document.querySelectorAll('.modal').forEach(modal => {
            modal.classList.remove('active');
        });
        document.body.style.overflow = 'auto';
    }
    
    // ===== CHARTS =====
    initCharts() {
        // Initialize any charts on page load
        this.createConfidenceGauge();
        this.createDistributionChart();
    }
    
    createConfidenceGauge() {
        const canvas = document.getElementById('confidenceGauge');
        if (!canvas) return;
        
        const ctx = canvas.getContext('2d');
        const confidence = parseFloat(canvas.dataset.confidence || 0);
        
        // Draw gauge
        const centerX = canvas.width / 2;
        const centerY = canvas.height / 2;
        const radius = 80;
        const startAngle = -Math.PI / 2;
        const endAngle = startAngle + (Math.PI * 2 * confidence);
        
        // Background arc
        ctx.beginPath();
        ctx.arc(centerX, centerY, radius, 0, Math.PI * 2);
        ctx.strokeStyle = '#e5e7eb';
        ctx.lineWidth = 20;
        ctx.stroke();
        
        // Confidence arc
        ctx.beginPath();
        ctx.arc(centerX, centerY, radius, startAngle, endAngle);
        ctx.strokeStyle = this.getGradientColor(ctx, confidence);
        ctx.lineWidth = 20;
        ctx.stroke();
        
        // Text
        ctx.font = 'bold 24px Inter';
        ctx.fillStyle = '#1f2937';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(`${Math.round(confidence * 100)}%`, centerX, centerY);
    }
    
    getGradientColor(ctx, value) {
        const gradient = ctx.createLinearGradient(0, 0, 200, 0);
        if (value < 0.3) {
            gradient.addColorStop(0, '#10b981');
            gradient.addColorStop(1, '#34d399');
        } else if (value < 0.6) {
            gradient.addColorStop(0, '#f59e0b');
            gradient.addColorStop(1, '#fbbf24');
        } else {
            gradient.addColorStop(0, '#ef4444');
            gradient.addColorStop(1, '#f87171');
        }
        return gradient;
    }
    
    createDistributionChart() {
        const canvas = document.getElementById('distributionChart');
        if (!canvas) return;
        
        const ctx = canvas.getContext('2d');
        const data = JSON.parse(canvas.dataset.distribution || '{}');
        
        // Draw pie chart
        const centerX = canvas.width / 2;
        const centerY = canvas.height / 2;
        const radius = 100;
        
        let startAngle = 0;
        const colors = ['#ef4444', '#f59e0b', '#10b981'];
        const labels = ['Hate', 'Offensive', 'Neutral'];
        
        Object.values(data).forEach((value, index) => {
            if (value === 0) return;
            
            const sliceAngle = (value / 100) * (Math.PI * 2);
            const endAngle = startAngle + sliceAngle;
            
            // Draw slice
            ctx.beginPath();
            ctx.moveTo(centerX, centerY);
            ctx.arc(centerX, centerY, radius, startAngle, endAngle);
            ctx.closePath();
            ctx.fillStyle = colors[index];
            ctx.fill();
            
            // Draw label
            const labelAngle = startAngle + sliceAngle / 2;
            const labelX = centerX + Math.cos(labelAngle) * radius * 0.7;
            const labelY = centerY + Math.sin(labelAngle) * radius * 0.7;
            
            ctx.font = 'bold 12px Inter';
            ctx.fillStyle = 'white';
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            ctx.fillText(labels[index], labelX, labelY);
            
            startAngle = endAngle;
        });
    }
    
    // ===== FORM VALIDATION =====
    initFormValidation() {
        document.querySelectorAll('form[data-validate]').forEach(form => {
            form.addEventListener('submit', (e) => {
                if (!this.validateForm(form)) {
                    e.preventDefault();
                }
            });
        });
        
        // Real-time validation
        document.querySelectorAll('input[required], textarea[required]').forEach(field => {
            field.addEventListener('input', () => {
                this.validateField(field);
            });
            
            field.addEventListener('blur', () => {
                this.validateField(field);
            });
        });
    }
    
    validateForm(form) {
        let isValid = true;
        const fields = form.querySelectorAll('input[required], textarea[required]');
        
        fields.forEach(field => {
            if (!this.validateField(field)) {
                isValid = false;
            }
        });

        const textField = form.querySelector('#textInput');
        const fileField = form.querySelector('#fileInput');
        const urlField = form.querySelector('#urlInput');
        if (textField || fileField || urlField) {
            const hasText = textField && textField.value.trim().length > 0;
            const hasFile = fileField && fileField.files && fileField.files.length > 0;
            const hasUrl = urlField && urlField.value.trim().length > 0;
            if (!hasText && !hasFile && !hasUrl) {
                this.showToast('Please enter text, upload a file, or provide a URL.', 'warning');
                this.hideLoader();
                isValid = false;
            }
        }
        
        return isValid;
    }
    
    validateField(field) {
        const value = field.value.trim();
        const isValid = value.length > 0;
        
        field.classList.toggle('error', !isValid);
        
        // Show error message
        const errorEl = field.parentElement.querySelector('.error-message');
        if (!isValid) {
            if (!errorEl) {
                const msg = document.createElement('div');
                msg.className = 'error-message';
                msg.textContent = 'This field is required';
                msg.style.color = '#ef4444';
                msg.style.fontSize = '0.85rem';
                msg.style.marginTop = '5px';
                field.parentElement.appendChild(msg);
            }
        } else if (errorEl) {
            errorEl.remove();
        }
        
        return isValid;
    }
    
    // ===== KEYBOARD SHORTCUTS =====
    initKeyboardShortcuts() {
        document.addEventListener('keydown', (e) => {
            // Ctrl/Cmd + Enter to submit form
            if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
                const form = document.querySelector('form');
                if (form) {
                    if (typeof form.requestSubmit === 'function') {
                        form.requestSubmit();
                    } else {
                        form.submit();
                    }
                }
            }
            
            // Esc to close modals
            if (e.key === 'Escape') {
                this.closeAllModals();
            }
            
            // Ctrl/Cmd + S to save
            if ((e.ctrlKey || e.metaKey) && e.key === 's') {
                e.preventDefault();
                this.showToast('Quick save feature coming soon!', 'info');
            }
        });
    }
    
    // ===== THEME TOGGLE =====
    initTheme() {
        const themeToggle = document.getElementById('themeToggle');
        if (!themeToggle) return;
        
        // Check for saved theme
        const savedTheme = localStorage.getItem('theme') || 'light';
        this.setTheme(savedTheme);
        
        themeToggle.addEventListener('click', () => {
            const currentTheme = document.body.getAttribute('data-theme') || 'light';
            const newTheme = currentTheme === 'light' ? 'dark' : 'light';
            this.setTheme(newTheme);
        });
    }
    
    setTheme(theme) {
        document.body.setAttribute('data-theme', theme);
        localStorage.setItem('theme', theme);
        
        const icon = document.querySelector('#themeToggle i');
        if (icon) {
            icon.className = theme === 'light' ? 'fas fa-moon' : 'fas fa-sun';
        }
    }
    
    // ===== TOAST NOTIFICATIONS =====
    showToast(message, type = 'info', duration = 3000) {
        const toast = document.createElement('div');
        toast.className = `toast toast-${type}`;
        const iconEl = document.createElement('div');
        iconEl.className = 'toast-icon';
        iconEl.textContent = this.getToastIcon(type);

        const messageEl = document.createElement('div');
        messageEl.className = 'toast-message';
        messageEl.textContent = message;

        const closeBtn = document.createElement('button');
        closeBtn.className = 'toast-close';
        closeBtn.textContent = '×';

        toast.appendChild(iconEl);
        toast.appendChild(messageEl);
        toast.appendChild(closeBtn);
        
        // Style the toast
        toast.style.position = 'fixed';
        toast.style.bottom = '20px';
        toast.style.right = '20px';
        toast.style.backgroundColor = 'white';
        toast.style.color = '#1f2937';
        toast.style.padding = '12px 20px';
        toast.style.borderRadius = '12px';
        toast.style.boxShadow = '0 10px 25px rgba(0,0,0,0.1)';
        toast.style.display = 'flex';
        toast.style.alignItems = 'center';
        toast.style.gap = '10px';
        toast.style.zIndex = '10001';
        toast.style.animation = 'slideIn 0.3s ease';
        
        if (type === 'success') {
            toast.style.borderLeft = '4px solid #10b981';
        } else if (type === 'error') {
            toast.style.borderLeft = '4px solid #ef4444';
        } else if (type === 'warning') {
            toast.style.borderLeft = '4px solid #f59e0b';
        } else {
            toast.style.borderLeft = '4px solid #6366f1';
        }
        
        document.body.appendChild(toast);
        
        // Close button
        toast.querySelector('.toast-close').addEventListener('click', () => {
            toast.remove();
        });
        
        // Auto remove
        setTimeout(() => {
            if (toast.parentElement) {
                toast.style.animation = 'fadeOut 0.3s ease';
                setTimeout(() => toast.remove(), 300);
            }
        }, duration);
    }
    
    getToastIcon(type) {
        const icons = {
            success: '✓',
            error: '✗',
            warning: '⚠',
            info: 'ℹ'
        };
        return icons[type] || 'ℹ';
    }
    
    // ===== PARTICLES BACKGROUND =====
    initParticles() {
        const canvas = document.getElementById('particles');
        if (!canvas) return;
        
        const ctx = canvas.getContext('2d');
        let particles = [];
        
        canvas.width = window.innerWidth;
        canvas.height = window.innerHeight;
        
        class Particle {
            constructor() {
                this.x = Math.random() * canvas.width;
                this.y = Math.random() * canvas.height;
                this.vx = (Math.random() - 0.5) * 0.5;
                this.vy = (Math.random() - 0.5) * 0.5;
                this.radius = Math.random() * 2;
                this.color = `rgba(99, 102, 241, ${Math.random() * 0.5})`;
            }
            
            update() {
                this.x += this.vx;
                this.y += this.vy;
                
                if (this.x < 0 || this.x > canvas.width) this.vx *= -1;
                if (this.y < 0 || this.y > canvas.height) this.vy *= -1;
            }
            
            draw() {
                ctx.beginPath();
                ctx.arc(this.x, this.y, this.radius, 0, Math.PI * 2);
                ctx.fillStyle = this.color;
                ctx.fill();
            }
        }
        
        // Create particles
        for (let i = 0; i < 50; i++) {
            particles.push(new Particle());
        }
        
        function animate() {
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            
            particles.forEach(particle => {
                particle.update();
                particle.draw();
            });
            
            requestAnimationFrame(animate);
        }
        
        animate();
        
        // Handle resize
        window.addEventListener('resize', () => {
            canvas.width = window.innerWidth;
            canvas.height = window.innerHeight;
        });
    }
}

// Initialize UI
document.addEventListener('DOMContentLoaded', () => {
    window.ui = new HateSpeechUI();
});