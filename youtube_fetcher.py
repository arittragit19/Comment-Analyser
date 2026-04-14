from googleapiclient.discovery import build
import re

class YouTubeFetcher:
    def __init__(self, api_key):
        self.api_key = api_key
        self.youtube = build('youtube', 'v3', developerKey=api_key)
    
    def extract_video_id(self, url):
        """Extract video ID from YouTube URL"""
        patterns = [
            r'(?:youtube\.com\/watch\?v=)([\w-]+)',
            r'(?:youtu\.be\/)([\w-]+)',
            r'(?:youtube\.com\/embed\/)([\w-]+)'
        ]
        
        for pattern in patterns:
            match = re.search(pattern, url)
            if match:
                return match.group(1)
        return None
    
    def get_video_comments(self, video_id, max_comments=100):
        """Fetch comments from YouTube video"""
        comments = []
        
        try:
            request = self.youtube.commentThreads().list(
                part='snippet',
                videoId=video_id,
                maxResults=min(max_comments, 100),
                textFormat='plainText'
            )
            
            while request and len(comments) < max_comments:
                response = request.execute()
                
                for item in response['items']:
                    comment = item['snippet']['topLevelComment']['snippet']['textDisplay']
                    comments.append(comment)
                    
                    if len(comments) >= max_comments:
                        break
                
                request = self.youtube.commentThreads().list_next(request, response)
                
        except Exception as e:
            print(f"Error fetching comments: {e}")
            
        return comments

# Note: You need to get a YouTube Data API v3 key
# Go to Google Cloud Console -> Enable YouTube Data API v3 -> Create credentials