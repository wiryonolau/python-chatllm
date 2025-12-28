document.addEventListener('DOMContentLoaded', function() {
    const chatLog = document.getElementById('chatLog');
    const messageInput = document.getElementById('messageInput');
    const sendButton = document.getElementById('sendButton');
    const statusDiv = document.getElementById('status');
    
    // Send message on button click
    sendButton.addEventListener('click', sendMessage);
    
    // Send message on Enter key
    messageInput.addEventListener('keypress', function(e) {
        if (e.key === 'Enter') {
            sendMessage();
        }
    });
    
    // Focus input
    messageInput.focus();
    
    async function sendMessage() {
        const message = messageInput.value.trim();
        if (!message) return;
        
        // Add user message
        addMessage(message, 'user');
        messageInput.value = '';
        sendButton.disabled = true;
        
        // Show thinking indicator
        const typingId = showTyping();
        
        try {
            const response = await fetch('/chat', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({message: message})
            });
            
            if (!response.ok) {
                throw new Error(`HTTP ${response.status}`);
            }
            
            const data = await response.json();
            
            // Remove typing indicator
            hideTyping(typingId);
            
            // Add bot response
            const tag = data.is_erp ? 
                '<span class="erp-tag">ERP</span>' : 
                '<span class="non-erp-tag">Non-ERP</span>';
            
            const confidence = data.confidence ? 
                ` (${Math.round(data.confidence * 100)}%)` : '';
            
            addMessage(data.response + ' ' + tag + confidence, 'bot');
            
        } catch (error) {
            hideTyping(typingId);
            addMessage('Error: ' + error.message, 'bot');
            console.error('Chat error:', error);
        } finally {
            sendButton.disabled = false;
            messageInput.focus();
        }
    }
    
    function addMessage(text, sender) {
        const messageDiv = document.createElement('div');
        messageDiv.className = `message ${sender}-message`;
        messageDiv.innerHTML = text;
        chatLog.appendChild(messageDiv);
        chatLog.scrollTop = chatLog.scrollHeight;
    }
    
    function showTyping() {
        const typingDiv = document.createElement('div');
        typingDiv.className = 'message bot-message typing';
        typingDiv.id = 'typing-indicator';
        typingDiv.textContent = 'Thinking...';
        chatLog.appendChild(typingDiv);
        chatLog.scrollTop = chatLog.scrollHeight;
        return typingDiv.id;
    }
    
    function hideTyping(id) {
        const typingDiv = document.getElementById(id);
        if (typingDiv) {
            typingDiv.remove();
        }
    }
    
    // Example queries for quick testing
    const examples = [
        "What is the stock level for laptops?",
        "Show me recent sales orders",
        "How many employees are absent today?",
        "Generate purchase order report",
        "What invoices are pending payment?"
    ];
    
    // Add example buttons (optional)
    // addExampleButtons(examples);
});

// Optional: Add example buttons
function addExampleButtons(examples) {
    const inputArea = document.querySelector('.input-area');
    const exampleDiv = document.createElement('div');
    exampleDiv.className = 'examples';
    exampleDiv.innerHTML = '<p>Try: </p>';
    
    examples.forEach(example => {
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'example-button';
        button.textContent = example.substring(0, 30) + '...';
        button.onclick = () => {
            document.getElementById('messageInput').value = example;
        };
        exampleDiv.appendChild(button);
    });
    
    inputArea.parentNode.insertBefore(exampleDiv, inputArea);
}