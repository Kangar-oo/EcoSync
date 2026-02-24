// EcoSync Frontend JavaScript

class EcoSync {
    constructor() {
        this.stream = null;
        this.cameraActive = false;
        this.translationHistory = [];
        this.emotionData = [];
        this.signDetectionInterval = null;
        this.emotionDetectionInterval = null;
        this.performanceInterval = null;
        
        this.initializeElements();
        this.bindEvents();
        this.startPerformanceMonitoring();
    }

    initializeElements() {
        // Camera elements
        this.videoElement = document.getElementById('cameraFeed');
        this.startBtn = document.getElementById('startCamera');
        this.stopBtn = document.getElementById('stopCamera');
        this.placeholder = document.getElementById('cameraPlaceholder');
        
        // Emotion elements
        this.emotionText = document.getElementById('emotionText');
        this.confidenceText = document.getElementById('confidenceText');
        this.emotionDot = document.querySelector('.emotion-dot');
        
        // Translation elements
        this.translationOutput = document.getElementById('translationOutput');
        this.translationHistoryDiv = document.getElementById('translationHistory');
        
        // Status elements
        this.recordingStatus = document.getElementById('recordingStatus');
        this.gpuStatus = document.getElementById('gpuStatus');
        this.latencyStatus = document.getElementById('latencyStatus');
        this.performanceStatus = document.getElementById('performanceStatus');
        
        // Control buttons
        this.clearBtn = document.getElementById('clearTranslation');
        this.copyBtn = document.getElementById('copyTranslation');
        this.speakBtn = document.getElementById('speakTranslation');
    }

    bindEvents() {
        // Camera controls
        this.startBtn.addEventListener('click', () => this.startCamera());
        this.stopBtn.addEventListener('click', () => this.stopCamera());
        
        // Translation controls
        this.clearBtn.addEventListener('click', () => this.clearTranslation());
        this.copyBtn.addEventListener('click', () => this.copyTranslation());
        this.speakBtn.addEventListener('click', () => this.speakTranslation());
        
        // Keyboard shortcuts
        document.addEventListener('keydown', (e) => {
            if (e.key === ' ' && e.target.tagName !== 'INPUT') {
                e.preventDefault();
                this.cameraActive ? this.stopCamera() : this.startCamera();
            }
            if (e.ctrlKey && e.key === 'c') {
                e.preventDefault();
                this.copyTranslation();
            }
        });
    }

    async startCamera() {
        try {
            this.showLoadingState();
            
            const constraints = {
                video: {
                    width: { ideal: 1280, max: 1920 },
                    height: { ideal: 720, max: 1080 },
                    facingMode: 'user',
                    frameRate: { ideal: 30, max: 60 }
                },
                audio: false
            };

            this.stream = await navigator.mediaDevices.getUserMedia(constraints);
            
            this.videoElement.srcObject = this.stream;
            this.placeholder.style.display = 'none';
            this.cameraActive = true;
            
            this.updateCameraButtons(true);
            this.updateStatus('Recording');
            
            // Start detection simulations
            this.startEmotionDetection();
            this.startSignDetection();
            
            this.showNotification('Camera started successfully', 'success');
            
        } catch (error) {
            console.error('Camera access error:', error);
            this.showNotification('Unable to access camera. Please check permissions.', 'error');
            this.hideLoadingState();
        }
    }

    stopCamera() {
        if (this.stream) {
            this.stream.getTracks().forEach(track => track.stop());
            this.videoElement.srcObject = null;
            this.stream = null;
        }
        
        this.placeholder.style.display = 'flex';
        this.cameraActive = false;
        
        this.updateCameraButtons(false);
        this.updateStatus('Not Recording');
        
        // Stop detection simulations
        this.stopEmotionDetection();
        this.stopSignDetection();
        
        this.showNotification('Camera stopped', 'info');
    }

    updateCameraButtons(isActive) {
        this.startBtn.disabled = isActive;
        this.stopBtn.disabled = !isActive;
        
        if (isActive) {
            this.startBtn.classList.add('opacity-50');
            this.stopBtn.classList.remove('opacity-50');
        } else {
            this.startBtn.classList.remove('opacity-50');
            this.stopBtn.classList.add('opacity-50');
        }
    }

    updateStatus(status) {
        this.recordingStatus.textContent = status;
    }

    // Emotion Detection
    startEmotionDetection() {
        const emotions = [
            { name: 'Happy', color: 'bg-green-500', baseConfidence: 75 },
            { name: 'Neutral', color: 'bg-blue-500', baseConfidence: 60 },
            { name: 'Focused', color: 'bg-yellow-500', baseConfidence: 80 },
            { name: 'Excited', color: 'bg-purple-500', baseConfidence: 85 },
            { name: 'Calm', color: 'bg-teal-500', baseConfidence: 70 },
            { name: 'Curious', color: 'bg-pink-500', baseConfidence: 65 }
        ];

        this.emotionDetectionInterval = setInterval(() => {
            if (!this.cameraActive) return;
            
            const emotion = emotions[Math.floor(Math.random() * emotions.length)];
            const confidence = emotion.baseConfidence + Math.floor(Math.random() * 20) - 10;
            const finalConfidence = Math.max(50, Math.min(95, confidence));
            
            this.updateEmotion(emotion, finalConfidence);
        }, 2000);
    }

    stopEmotionDetection() {
        if (this.emotionDetectionInterval) {
            clearInterval(this.emotionDetectionInterval);
            this.emotionDetectionInterval = null;
        }
    }

    updateEmotion(emotion, confidence) {
        this.emotionText.textContent = emotion.name;
        this.confidenceText.textContent = confidence + '%';
        
        // Update emotion dot color
        this.emotionDot.className = `emotion-dot ${emotion.color}`;
        
        // Store emotion data
        this.emotionData.push({
            emotion: emotion.name,
            confidence: confidence,
            timestamp: new Date()
        });
        
        // Keep only last 50 emotions
        if (this.emotionData.length > 50) {
            this.emotionData.shift();
        }
    }

    // Sign Detection
    startSignDetection() {
        const signs = [
            "Hello, how are you?",
            "My name is Alex",
            "Nice to meet you",
            "Thank you very much",
            "Have a great day",
            "I need help please",
            "Where is the bathroom?",
            "What time is it?",
            "I am learning sign language",
            "Can you help me?",
            "Good morning",
            "See you later",
            "I understand",
            "Please repeat",
            "I don't understand"
        ];

        this.signDetectionInterval = setInterval(() => {
            if (!this.cameraActive) return;
            
            const randomSign = signs[Math.floor(Math.random() * signs.length)];
            this.addTranslation(randomSign);
        }, 4000 + Math.random() * 3000); // 4-7 seconds
    }

    stopSignDetection() {
        if (this.signDetectionInterval) {
            clearInterval(this.signDetectionInterval);
            this.signDetectionInterval = null;
        }
    }

    addTranslation(text) {
        const timestamp = new Date().toLocaleTimeString();
        
        // Add fade-in animation
        const translationHtml = `
            <div class="fade-in">
                <p class="text-gray-800">${text}</p>
                <p class="text-xs text-gray-500 mt-1">${timestamp}</p>
            </div>
        `;
        
        this.translationOutput.innerHTML = translationHtml;
        
        // Add to history
        this.addToHistory(text, timestamp);
        
        // Trigger speech if auto-speak is enabled
        if (this.getAutoSpeakSetting()) {
            setTimeout(() => this.speakTranslation(), 500);
        }
    }

    addToHistory(text, timestamp) {
        this.translationHistory.unshift({ text, timestamp });
        if (this.translationHistory.length > 10) {
            this.translationHistory.pop();
        }
        
        this.updateHistoryDisplay();
    }

    updateHistoryDisplay() {
        if (this.translationHistory.length === 0) {
            this.translationHistoryDiv.innerHTML = 
                '<div class="text-xs text-gray-600 p-2 bg-gray-50 rounded">No translations yet</div>';
            return;
        }
        
        const historyHtml = this.translationHistory
            .map((item, index) => `
                <div class="text-xs text-gray-600 p-2 bg-gray-50 rounded hover:bg-gray-100 transition cursor-pointer slide-in" 
                     style="animation-delay: ${index * 0.1}s"
                     onclick="ecosync.selectHistoryItem('${item.text}')">
                    <div class="font-medium">${item.text}</div>
                    <div class="text-gray-400">${item.timestamp}</div>
                </div>
            `).join('');
        
        this.translationHistoryDiv.innerHTML = historyHtml;
    }

    selectHistoryItem(text) {
        this.translationOutput.innerHTML = `
            <div class="fade-in">
                <p class="text-gray-800">${text}</p>
                <p class="text-xs text-gray-500 mt-1">From history</p>
            </div>
        `;
    }

    clearTranslation() {
        this.translationOutput.innerHTML = 
            '<div class="fade-in"><p class="text-sm">Waiting for sign input...</p></div>';
        this.showNotification('Translation cleared', 'info');
    }

    copyTranslation() {
        const text = this.translationOutput.textContent;
        if (text && text !== 'Waiting for sign input...') {
            navigator.clipboard.writeText(text).then(() => {
                this.showNotification('Translation copied to clipboard!', 'success');
            }).catch(() => {
                this.showNotification('Failed to copy translation', 'error');
            });
        } else {
            this.showNotification('No translation to copy', 'warning');
        }
    }

    speakTranslation() {
        const text = this.translationOutput.textContent;
        if (text && text !== 'Waiting for sign input...') {
            if ('speechSynthesis' in window) {
                // Cancel any ongoing speech
                window.speechSynthesis.cancel();
                
                const utterance = new SpeechSynthesisUtterance(text);
                utterance.rate = 1.0;
                utterance.pitch = 1.0;
                utterance.volume = 1.0;
                
                // Get available voices and prefer female voice
                const voices = window.speechSynthesis.getVoices();
                const femaleVoice = voices.find(voice => voice.name.includes('Female'));
                if (femaleVoice) {
                    utterance.voice = femaleVoice;
                }
                
                utterance.onstart = () => {
                    this.speakBtn.disabled = true;
                    this.speakBtn.innerHTML = '<i class="fas fa-stop mr-1"></i> Stop';
                };
                
                utterance.onend = () => {
                    this.speakBtn.disabled = false;
                    this.speakBtn.innerHTML = '<i class="fas fa-volume-up mr-1"></i> Speak Translation';
                };
                
                window.speechSynthesis.speak(utterance);
            } else {
                this.showNotification('Text-to-speech not supported in this browser', 'error');
            }
        } else {
            this.showNotification('No translation to speak', 'warning');
        }
    }

    // Performance Monitoring
    startPerformanceMonitoring() {
        this.performanceInterval = setInterval(() => {
            this.updatePerformanceMetrics();
        }, 3000);
    }

    updatePerformanceMetrics() {
        // Simulate performance metrics
        const latency = Math.floor(Math.random() * 20) + 35; // 35-55ms
        const performance = latency < 50 ? 'Optimal' : latency < 70 ? 'Good' : 'Fair';
        const gpuStatus = Math.random() > 0.1 ? 'Active' : 'Idle';
        
        this.latencyStatus.textContent = latency + 'ms';
        this.performanceStatus.textContent = performance;
        this.gpuStatus.textContent = gpuStatus;
        
        // Update performance status color
        const performanceElement = this.performanceStatus.parentElement;
        performanceElement.className = performance === 'Optimal' ? 'text-green-600' : 
                                     performance === 'Good' ? 'text-yellow-600' : 'text-red-600';
    }

    // Utility Functions
    showLoadingState() {
        this.startBtn.innerHTML = '<div class="loading-spinner inline-block w-4 h-4 mr-2"></div> Starting...';
        this.startBtn.disabled = true;
    }

    hideLoadingState() {
        this.startBtn.innerHTML = '<i class="fas fa-play mr-1"></i> Start';
        this.startBtn.disabled = false;
    }

    showNotification(message, type = 'info') {
        // Create notification element
        const notification = document.createElement('div');
        notification.className = `fixed top-4 right-4 p-4 rounded-lg shadow-lg z-50 fade-in ${
            type === 'success' ? 'bg-green-500 text-white' :
            type === 'error' ? 'bg-red-500 text-white' :
            type === 'warning' ? 'bg-yellow-500 text-white' :
            'bg-blue-500 text-white'
        }`;
        
        notification.innerHTML = `
            <div class="flex items-center">
                <i class="fas fa-${
                    type === 'success' ? 'check-circle' :
                    type === 'error' ? 'exclamation-circle' :
                    type === 'warning' ? 'exclamation-triangle' :
                    'info-circle'
                } mr-2"></i>
                <span>${message}</span>
            </div>
        `;
        
        document.body.appendChild(notification);
        
        // Remove notification after 3 seconds
        setTimeout(() => {
            notification.style.opacity = '0';
            setTimeout(() => {
                document.body.removeChild(notification);
            }, 300);
        }, 3000);
    }

    getAutoSpeakSetting() {
        // Could be stored in localStorage
        return localStorage.getItem('autospeak') === 'true';
    }

    setAutoSpeakSetting(enabled) {
        localStorage.setItem('autospeak', enabled.toString());
    }

    // Export data
    exportTranslationHistory() {
        const data = {
            translations: this.translationHistory,
            emotions: this.emotionData,
            exportDate: new Date().toISOString()
        };
        
        const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
        const url = URL.createObjectURL(blob);
        
        const a = document.createElement('a');
        a.href = url;
        a.download = `echosync-export-${new Date().toISOString().split('T')[0]}.json`;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(url);
        
        this.showNotification('Translation history exported', 'success');
    }

    // Cleanup
    destroy() {
        this.stopCamera();
        
        if (this.performanceInterval) {
            clearInterval(this.performanceInterval);
        }
        
        // Remove event listeners
        this.startBtn.removeEventListener('click', () => this.startCamera());
        this.stopBtn.removeEventListener('click', () => this.stopCamera());
        this.clearBtn.removeEventListener('click', () => this.clearTranslation());
        this.copyBtn.removeEventListener('click', () => this.copyTranslation());
        this.speakBtn.removeEventListener('click', () => this.speakTranslation());
    }
}

// Initialize EcoSync when DOM is loaded
document.addEventListener('DOMContentLoaded', () => {
    window.ecosync = new EcoSync();
    
    // Load voices for speech synthesis
    if ('speechSynthesis' in window) {
        window.speechSynthesis.getVoices();
    }
    
    // Add keyboard shortcut info
    console.log('EcoSync initialized. Press SPACE to toggle camera, CTRL+C to copy translation.');
});

// Handle page visibility changes
document.addEventListener('visibilitychange', () => {
    if (document.hidden) {
        // Pause processing when tab is not visible
        if (window.ecosync && window.ecosync.cameraActive) {
            console.log('Pausing detection due to tab visibility');
        }
    } else {
        // Resume processing when tab becomes visible
        if (window.ecosync && window.ecosync.cameraActive) {
            console.log('Resuming detection due to tab visibility');
        }
    }
});

// Handle page unload
window.addEventListener('beforeunload', () => {
    if (window.ecosync) {
        window.ecosync.destroy();
    }
});
